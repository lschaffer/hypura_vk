using System.Diagnostics;
using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Threading;

namespace HypuraTray;

public enum ServerState
{
    Stopped,
    Starting,
    Running,
    /// <summary>Something else (CLI, another tray) is already serving on the port.</summary>
    External,
    Error,
}

public partial class App : Application
{
    public TraySettings Settings { get; private set; } = TraySettings.Load();
    public ServerProcess Server { get; } = new();
    public HypuraClient Client { get; } = new();
    public ServerState State { get; private set; } = ServerState.Stopped;
    public event Action? StateChanged;

    IClassicDesktopStyleApplicationLifetime? _desktop;
    TrayIcon? _tray;
    NativeMenuItem? _statusItem, _startItem, _stopItem, _restartItem;
    MainWindow? _window;
    LogWindow? _logWindow;
    readonly Dictionary<ServerState, WindowIcon> _icons = new();
    bool _refreshing;

    public bool IsQuitting { get; private set; }

    public static App Instance => (App)Current!;

    public override void Initialize() => AvaloniaXamlLoader.Load(this);

    public override void OnFrameworkInitializationCompleted()
    {
        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime desktop)
        {
            _desktop = desktop;
            desktop.ShutdownMode = ShutdownMode.OnExplicitShutdown;
            desktop.Exit += (_, _) => Server.Dispose();

            Client.Port = Settings.Port;
            BuildTray();

            var timer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(2) };
            timer.Tick += async (_, _) => await RefreshStateAsync();
            timer.Start();

            Dispatcher.UIThread.Post(async () =>
            {
                // Don't start a second server if one is already on the port.
                if (Settings.AutoStartServer && !await Client.IsUpAsync())
                    Server.Start(Settings);
                await RefreshStateAsync();
            });
        }
        base.OnFrameworkInitializationCompleted();
    }

    void BuildTray()
    {
        _statusItem = new NativeMenuItem("Hypura: stopped") { IsEnabled = false };
        var dashboard = new NativeMenuItem("Dashboard & Models…");
        dashboard.Click += (_, _) => ShowWindow(MainWindow.DashboardTab);
        var settings = new NativeMenuItem("Settings…");
        settings.Click += (_, _) => ShowWindow(MainWindow.SettingsTab);
        _startItem = new NativeMenuItem("Start Server");
        _startItem.Click += async (_, _) => { Server.Start(Settings); await RefreshStateAsync(); };
        _stopItem = new NativeMenuItem("Stop Server");
        _stopItem.Click += async (_, _) => { Server.Stop(); await RefreshStateAsync(); };
        _restartItem = new NativeMenuItem("Restart Server");
        _restartItem.Click += async (_, _) => await RestartAsync();
        var copyUrl = new NativeMenuItem("Copy Local URL");
        copyUrl.Click += (_, _) => CopyToClipboard(Client.BaseUrl);
        var openLog = new NativeMenuItem("Log Window…");
        openLog.Click += (_, _) => ShowLogWindow();
        var webDashboard = new NativeMenuItem("Open Web Dashboard");
        webDashboard.Click += (_, _) => OpenWebDashboard();
        var quit = new NativeMenuItem("Quit Hypura");
        quit.Click += (_, _) => Quit();

        var menu = new NativeMenu();
        foreach (var item in new NativeMenuItemBase[]
                 {
                     _statusItem, new NativeMenuItemSeparator(), dashboard, settings,
                     new NativeMenuItemSeparator(), _startItem, _stopItem, _restartItem,
                     new NativeMenuItemSeparator(), webDashboard, copyUrl, openLog,
                     new NativeMenuItemSeparator(), quit,
                 })
            menu.Items.Add(item);

        _tray = new TrayIcon
        {
            Icon = IconFor(ServerState.Stopped),
            ToolTipText = "Hypura",
            Menu = menu,
            IsVisible = true,
        };
        _tray.Clicked += (_, _) => ShowWindow(MainWindow.DashboardTab);
        TrayIcon.SetIcons(this, new TrayIcons { _tray });
        ApplyStateToTray();
    }

    public async Task RefreshStateAsync()
    {
        if (_refreshing)
            return;
        _refreshing = true;
        try
        {
            var up = await Client.IsUpAsync();
            var next = Server.IsRunning
                ? (up ? ServerState.Running : ServerState.Starting)
                : up ? ServerState.External
                : Server.LastError != null ? ServerState.Error
                : ServerState.Stopped;
            if (next != State)
            {
                State = next;
                ApplyStateToTray();
                StateChanged?.Invoke();
            }
        }
        finally
        {
            _refreshing = false;
        }
    }

    public string DescribeState() => State switch
    {
        ServerState.Running => $"Running on {Client.BaseUrl}",
        ServerState.Starting => "Starting…",
        ServerState.External => $"Running on {Client.BaseUrl} (started outside the tray)",
        ServerState.Error => Server.LastError ?? "Error",
        _ => "Stopped",
    };

    void ApplyStateToTray()
    {
        if (_tray == null)
            return;
        var text = "Hypura: " + DescribeState();
        _tray.Icon = IconFor(State);
        // Windows caps tooltip length at 127 chars.
        _tray.ToolTipText = text.Length > 120 ? text[..120] + "…" : text;
        _statusItem!.Header = text;
        var own = Server.IsRunning;
        _startItem!.IsEnabled = !own && State != ServerState.External;
        _stopItem!.IsEnabled = own;
        _restartItem!.IsEnabled = State != ServerState.External;
    }

    /// <summary>Stop the tray-owned server and start it again, unless another server holds the port.</summary>
    public async Task RestartAsync()
    {
        Server.Stop();
        if (!await Client.IsUpAsync())
            Server.Start(Settings);
        await RefreshStateAsync();
    }

    /// <summary>Persist new settings and restart the tray-owned server with them.</summary>
    public async Task ApplySettingsAsync(TraySettings updated)
    {
        updated.Save();
        Settings = updated;
        Client.Port = updated.Port;
        await RestartAsync();
    }

    void ShowWindow(int tab)
    {
        _window ??= new MainWindow();
        _window.SelectTab(tab);
        _window.Show();
        if (_window.WindowState == WindowState.Minimized)
            _window.WindowState = WindowState.Normal;
        _window.Activate();
    }

    /// <summary>
    /// Open the server's web dashboard in the default browser. Returns an error
    /// message instead when the port is one browsers refuse (e.g. 6000).
    /// </summary>
    public string? OpenWebDashboard()
    {
        if (TraySettings.IsBrowserBlockedPort(Client.Port))
        {
            var msg = $"Browsers block port {Client.Port} (ERR_UNSAFE_PORT). " +
                      "Choose another port in Settings, e.g. 8700, to use the web dashboard.";
            // From the tray menu there is no window to show the message in yet.
            ShowWindow(MainWindow.SettingsTab);
            _window?.ShowSettingsMessage(msg);
            return msg;
        }
        Process.Start(new ProcessStartInfo(Client.BaseUrl + "/dashboard") { UseShellExecute = true });
        return null;
    }

    /// <summary>Show the live log window (one instance; recreated after it is closed).</summary>
    public void ShowLogWindow()
    {
        if (_logWindow == null)
        {
            _logWindow = new LogWindow();
            _logWindow.Closed += (_, _) => _logWindow = null;
        }
        _logWindow.Show();
        if (_logWindow.WindowState == WindowState.Minimized)
            _logWindow.WindowState = WindowState.Normal;
        _logWindow.Activate();
    }

    public static void OpenLogInEditor()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(TraySettings.LogPath)!);
        if (!File.Exists(TraySettings.LogPath))
            File.WriteAllText(TraySettings.LogPath, "");
        Process.Start(new ProcessStartInfo("notepad.exe", $"\"{TraySettings.LogPath}\"") { UseShellExecute = true });
    }

    static void CopyToClipboard(string text)
    {
        // The tray has no TopLevel (and so no Avalonia clipboard) when no window is open.
        var psi = new ProcessStartInfo("clip.exe") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardInput = true };
        using var p = Process.Start(psi);
        if (p == null)
            return;
        p.StandardInput.Write(text);
        p.StandardInput.Close();
        p.WaitForExit(2000);
    }

    void Quit()
    {
        IsQuitting = true;
        if (_tray != null)
            _tray.IsVisible = false;
        Server.Dispose();
        _desktop?.Shutdown();
    }

    WindowIcon IconFor(ServerState state)
    {
        if (_icons.TryGetValue(state, out var cached))
            return cached;

        var color = state switch
        {
            ServerState.Running => Color.FromRgb(0x2E, 0xA0, 0x43),
            ServerState.External => Color.FromRgb(0x1F, 0x77, 0xB4),
            ServerState.Starting => Color.FromRgb(0xE0, 0x9F, 0x1F),
            ServerState.Error => Color.FromRgb(0xD1, 0x34, 0x38),
            _ => Color.FromRgb(0x80, 0x80, 0x80),
        };
        var bmp = new RenderTargetBitmap(new PixelSize(32, 32), new Vector(96, 96));
        using (var ctx = bmp.CreateDrawingContext())
        {
            ctx.DrawEllipse(new SolidColorBrush(color), null, new Point(16, 16), 15, 15);
            var text = new FormattedText("H", CultureInfo.InvariantCulture, FlowDirection.LeftToRight,
                new Typeface("Segoe UI", FontStyle.Normal, FontWeight.Bold), 20, Brushes.White);
            ctx.DrawText(text, new Point(16 - text.Width / 2, 16 - text.Height / 2));
        }
        var icon = new WindowIcon(bmp);
        _icons[state] = icon;
        return icon;
    }
}
