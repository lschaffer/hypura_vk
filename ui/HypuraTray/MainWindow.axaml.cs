using System.Globalization;
using System.Text.Json.Nodes;
using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using Avalonia.Threading;

namespace HypuraTray;

public partial class MainWindow : Window
{
    public const int DashboardTab = 0;
    public const int ModelsTab = 1;
    public const int SettingsTab = 2;

    readonly App _app = App.Instance;
    readonly DispatcherTimer _timer = new() { Interval = TimeSpan.FromSeconds(2) };
    JsonObject _profiles = new();
    bool _modelsLoaded;
    bool _polling;

    public MainWindow()
    {
        InitializeComponent();
        // Ticks while hidden are cheap no-ops (RefreshDashboardAsync checks IsVisible).
        _timer.Tick += async (_, _) => await RefreshDashboardAsync();
        _timer.Start();
        _app.StateChanged += () => _ = RefreshDashboardAsync();
        Tabs.SelectionChanged += async (_, _) => await OnTabShownAsync();
        LoadSettingsIntoForm();
    }

    public void SelectTab(int index) => Tabs.SelectedIndex = index;

    protected override async void OnOpened(EventArgs e)
    {
        base.OnOpened(e);
        await OnTabShownAsync();
    }

    protected override void OnClosing(WindowClosingEventArgs e)
    {
        // Closing the window only hides it; the tray keeps running.
        if (!_app.IsQuitting)
        {
            e.Cancel = true;
            Hide();
        }
        base.OnClosing(e);
    }

    async Task OnTabShownAsync()
    {
        switch (Tabs.SelectedIndex)
        {
            case DashboardTab:
                await RefreshDashboardAsync();
                break;
            case ModelsTab when !_modelsLoaded:
                await RefreshModelsAsync();
                break;
            case SettingsTab:
                LoadSettingsIntoForm();
                break;
        }
    }

    bool ServerReachable => _app.State is ServerState.Running or ServerState.External;

    // ---- Dashboard ---------------------------------------------------------

    async Task RefreshDashboardAsync()
    {
        if (_polling || !IsVisible)
            return;
        _polling = true;
        try
        {
            ServerStateText.Text = _app.DescribeState();
            StartButton.IsEnabled = !_app.Server.IsRunning && _app.State != ServerState.External;
            StopButton.IsEnabled = _app.Server.IsRunning;

            JsonObject? s = null;
            if (ServerReachable)
            {
                try
                {
                    s = await _app.Client.GetStatusAsync();
                }
                catch (Exception ex)
                {
                    DashboardMessage.Text = "Status unavailable: " + ex.Message;
                }
            }
            ShowStatus(s);
        }
        finally
        {
            _polling = false;
        }
    }

    void ShowStatus(JsonObject? s)
    {
        const string none = "—";
        var model = Json.Str(s?["loaded_model"]);
        var loading = s?["loading"] is JsonValue lv && lv.TryGetValue<bool>(out var isLoading) && isLoading;
        ModelText.Text = s == null ? none : loading ? "Loading model…" : model ?? "(none, loads on first request)";
        ArchText.Text = Json.Str(s?["architecture"]) ?? none;
        ModeText.Text = Json.Str(s?["inference_mode"]) ?? none;
        CtxText.Text = Json.Num(s?["context_size"]) is { } ctx ? $"{ctx:N0} tokens" : none;
        GpuLayersText.Text = model != null && Json.Num(s?["n_gpu_layers"]) is { } l ? $"{l:0}" : none;
        BatchText.Text = model != null && Json.Num(s?["prefill_batch"]) is { } b
            ? $"{b:0} ({Json.Str(s?["prefill_batch_source"]) ?? "auto"})"
            : none;

        var gen = Json.Num(s?["last_tok_per_sec"]) ?? 0;
        var prefill = Json.Num(s?["last_prefill_tok_per_sec"]) ?? 0;
        SpeedText.Text = s == null ? none
            : LiveProgress(s) is { } live ? live
            : gen > 0 || prefill > 0 ? $"{gen:0.0} tok/s generation · {prefill:0.0} tok/s prefill (last request)"
            : "no requests yet";
        CacheText.Text = Json.Num(s?["expert_cache_hit_rate"]) is { } hit ? $"{hit:P1}" : "n/a";
        IdleText.Text = model != null && Json.Num(s?["idle_seconds"]) is { } idle
            ? FormatDuration(idle)
            : none;

        double gpu = Json.Num(s?["gpu_bytes"]) ?? 0, ram = Json.Num(s?["ram_bytes"]) ?? 0, nvme = Json.Num(s?["nvme_bytes"]) ?? 0;
        var total = gpu + ram + nvme;
        SetBar(GpuBar, GpuBarText, gpu, total);
        SetBar(RamBar, RamBarText, ram, total);
        SetBar(NvmeBar, NvmeBarText, nvme, total);

        UnloadButton.IsEnabled = model != null;
    }

    /// <summary>In-flight request progress, or null when the server is idle.</summary>
    static string? LiveProgress(JsonObject s)
    {
        if (s["prefill_progress"] is JsonObject p && Json.Num(p["total_tokens"]) is { } total and > 0)
        {
            var done = Json.Num(p["processed_tokens"]) ?? 0;
            var rate = Json.Num(p["tok_per_sec"]) ?? 0;
            var eta = Json.Num(p["eta_secs"]) ?? 0;
            var etaText = rate > 0 ? " · ETA " + FormatDuration(eta) : "";
            return $"Prefilling prompt: {done:N0}/{total:N0} tokens ({done / total:P0}) · {rate:0.0} tok/s{etaText}";
        }
        if (s["generation_progress"] is JsonObject g)
        {
            var n = Json.Num(g["tokens_generated"]) ?? 0;
            var rate = Json.Num(g["tok_per_sec"]) ?? 0;
            return $"Generating: {n:N0} tokens · {rate:0.0} tok/s";
        }
        return null;
    }

    static string FormatDuration(double secs) =>
        TimeSpan.FromSeconds(secs).ToString(secs >= 3600 ? @"h\:mm\:ss" : @"m\:ss");

    static void SetBar(ProgressBar bar, TextBlock label, double bytes, double total)
    {
        var pct = total > 0 ? bytes / total * 100 : 0;
        bar.Value = pct;
        label.Text = total > 0 ? $"{FormatBytes(bytes)} ({pct:0}%)" : "—";
    }

    static string FormatBytes(double b) =>
        b >= 1L << 30 ? $"{b / (1L << 30):0.0} GB" : $"{b / (1L << 20):0} MB";

    async void OnUnload(object? sender, RoutedEventArgs e)
    {
        try
        {
            var err = await _app.Client.UnloadAsync();
            DashboardMessage.Text = err ?? "Model unloaded.";
        }
        catch (Exception ex)
        {
            DashboardMessage.Text = "Unload failed: " + ex.Message;
        }
        await RefreshDashboardAsync();
    }

    async void OnStart(object? sender, RoutedEventArgs e)
    {
        DashboardMessage.Text = _app.Server.Start(_app.Settings) ? "Starting server…" : _app.Server.LastError;
        await _app.RefreshStateAsync();
        await RefreshDashboardAsync();
    }

    async void OnStop(object? sender, RoutedEventArgs e)
    {
        _app.Server.Stop();
        DashboardMessage.Text = "Server stopped.";
        await _app.RefreshStateAsync();
        await RefreshDashboardAsync();
    }

    void OnOpenLog(object? sender, RoutedEventArgs e) => _app.ShowLogWindow();

    void OnOpenWebDashboard(object? sender, RoutedEventArgs e)
    {
        if (!ServerReachable)
        {
            DashboardMessage.Text = "Server is not running.";
            return;
        }
        _app.OpenWebDashboard();
    }

    public void ShowSettingsMessage(string text) => SettingsMessage.Text = text;

    // ---- Models & profiles -------------------------------------------------

    async void OnRefreshModels(object? sender, RoutedEventArgs e) => await RefreshModelsAsync();

    async Task RefreshModelsAsync()
    {
        if (!ServerReachable)
        {
            ModelsMessage.Text = "Server is not running.";
            return;
        }
        ModelsMessage.Text = "Loading…";
        try
        {
            var selected = ModelsList.SelectedItem as string;
            var names = await _app.Client.GetModelNamesAsync();
            _profiles = await _app.Client.GetProfilesAsync();
            ModelsList.ItemsSource = names;
            if (selected != null && names.Contains(selected))
                ModelsList.SelectedItem = selected;
            ModelsMessage.Text = $"{names.Count} model(s), {_profiles.Count} profile(s).";
            _modelsLoaded = true;
        }
        catch (Exception ex)
        {
            ModelsMessage.Text = "Could not list models: " + ex.Message;
        }
        ShowProfile(ModelsList.SelectedItem as string);
    }

    void OnModelSelected(object? sender, SelectionChangedEventArgs e) => ShowProfile(ModelsList.SelectedItem as string);

    void ShowProfile(string? model)
    {
        var hasModel = model != null;
        SaveProfileButton.IsEnabled = hasModel;
        DeleteProfileButton.IsEnabled = hasModel && _profiles.ContainsKey(model!);
        var p = hasModel ? _profiles[model!] as JsonObject : null;
        ProfileModelText.Text = !hasModel ? "Select a model" : p != null ? model : $"{model} (no profile)";
        ProfileCtxBox.Text = Json.Num(p?["context_size"]) is { } c ? c.ToString("0", CultureInfo.InvariantCulture) : "";
        SelectByText(ProfileKvCombo, Json.Str(p?["kv_quant"]) ?? "auto");
        SelectByText(ProfileEffortCombo, Json.Str(p?["reasoning_effort"]) ?? "default");
    }

    async void OnSaveProfile(object? sender, RoutedEventArgs e)
    {
        if (ModelsList.SelectedItem is not string model)
            return;
        // Start from the stored profile so fields this window doesn't edit
        // (e.g. sampling defaults set in the web dashboard) are kept.
        var body = _profiles[model]?.DeepClone() as JsonObject ?? new JsonObject();
        foreach (var key in new[] { "context_size", "kv_quant", "reasoning_effort" })
            body.Remove(key);
        body["model"] = model;
        var ctxText = ProfileCtxBox.Text?.Trim();
        if (!string.IsNullOrEmpty(ctxText))
        {
            if (!uint.TryParse(ctxText, NumberStyles.None, CultureInfo.InvariantCulture, out var ctx) || ctx < 256)
            {
                ModelsMessage.Text = "Context size must be a whole number ≥ 256.";
                return;
            }
            body["context_size"] = ctx;
        }
        if (SelectedText(ProfileKvCombo) is { } kv and not "auto")
            body["kv_quant"] = kv;
        if (SelectedText(ProfileEffortCombo) is { } effort and not "default")
            body["reasoning_effort"] = effort;

        try
        {
            await _app.Client.SaveProfileAsync(body);
            ModelsMessage.Text = body.Count == 1 ? $"Profile for {model} cleared." : $"Profile for {model} saved.";
        }
        catch (Exception ex)
        {
            ModelsMessage.Text = "Save failed: " + ex.Message;
        }
        await RefreshModelsAsync();
    }

    async void OnDeleteProfile(object? sender, RoutedEventArgs e)
    {
        if (ModelsList.SelectedItem is not string model)
            return;
        try
        {
            await _app.Client.DeleteProfileAsync(model);
            ModelsMessage.Text = $"Profile for {model} deleted.";
        }
        catch (Exception ex)
        {
            ModelsMessage.Text = "Delete failed: " + ex.Message;
        }
        await RefreshModelsAsync();
    }

    // ---- Settings ----------------------------------------------------------

    void LoadSettingsIntoForm()
    {
        var s = _app.Settings;
        HypuraPathBox.Text = s.HypuraPath;
        ResolvedPathText.Text = "Using: " + s.ResolveHypuraPath();
        PortBox.Value = s.Port;
        SelectByText(ContextCombo, s.Context.ToString(CultureInfo.InvariantCulture));
        SelectByText(KvCombo, string.IsNullOrEmpty(s.KvQuant) ? "auto" : s.KvQuant);
        IdleBox.Value = s.IdleTimeout;
        SelectByText(BatchCombo, string.IsNullOrEmpty(s.Batch) ? "auto" : s.Batch);
        ModelsDirBox.Text = s.ModelsDir;
        var modelsDir = s.ResolveModelsDir();
        ResolvedModelsDirText.Text = modelsDir == "" ? "Using: ~/.ollama/models only" : "Using: " + modelsDir;
        AutoStartBox.IsChecked = s.AutoStartServer;
    }

    async void OnBrowseModelsDir(object? sender, RoutedEventArgs e)
    {
        var current = ModelsDirBox.Text?.Trim();
        if (string.IsNullOrEmpty(current))
            current = _app.Settings.ResolveModelsDir();
        var options = new FolderPickerOpenOptions { Title = "Select models directory", AllowMultiple = false };
        if (!string.IsNullOrEmpty(current) && Directory.Exists(current))
            options.SuggestedStartLocation = await StorageProvider.TryGetFolderFromPathAsync(current);

        var picked = await StorageProvider.OpenFolderPickerAsync(options);
        if (picked.Count > 0 && picked[0].TryGetLocalPath() is { } path)
            ModelsDirBox.Text = path;
    }

    async void OnSaveSettings(object? sender, RoutedEventArgs e)
    {
        var s = _app.Settings.Clone();
        s.HypuraPath = HypuraPathBox.Text?.Trim() ?? "";
        s.Port = (int)(PortBox.Value ?? s.Port);
        s.Context = int.TryParse(SelectedText(ContextCombo), out var ctx) ? ctx : s.Context;
        s.KvQuant = SelectedText(KvCombo) is { } kv and not "auto" ? kv : "";
        s.IdleTimeout = (int)(IdleBox.Value ?? s.IdleTimeout);
        s.Batch = SelectedText(BatchCombo) is { } batch and not "auto" ? batch : "";
        s.ModelsDir = ModelsDirBox.Text?.Trim() ?? "";
        s.AutoStartServer = AutoStartBox.IsChecked == true;

        if (s.HypuraPath != "" && !File.Exists(s.HypuraPath))
        {
            SettingsMessage.Text = "hypura.exe not found at that path.";
            return;
        }
        if (s.ModelsDir != "" && !Directory.Exists(s.ModelsDir))
        {
            SettingsMessage.Text = "Models directory does not exist.";
            return;
        }

        try
        {
            await _app.ApplySettingsAsync(s);
            _modelsLoaded = false;
            SettingsMessage.Text = _app.Server.LastError
                ?? (TraySettings.IsBrowserBlockedPort(s.Port)
                    ? $"Saved. Server restarted. Note: browsers block port {s.Port}, so the web dashboard can't be opened on it."
                    : "Saved. Server restarted. Update your clients if the port changed.");
        }
        catch (Exception ex)
        {
            SettingsMessage.Text = "Could not save settings: " + ex.Message;
        }
        LoadSettingsIntoForm();
    }

    // ---- helpers -----------------------------------------------------------

    static string? SelectedText(ComboBox combo) => (combo.SelectedItem as ComboBoxItem)?.Content as string;

    static void SelectByText(ComboBox combo, string text)
    {
        var match = combo.Items.OfType<ComboBoxItem>()
            .FirstOrDefault(i => string.Equals(i.Content as string, text, StringComparison.OrdinalIgnoreCase));
        if (match == null)
        {
            // Keep unusual saved values (e.g. a custom context) selectable.
            match = new ComboBoxItem { Content = text };
            combo.Items.Add(match);
        }
        combo.SelectedItem = match;
    }
}
