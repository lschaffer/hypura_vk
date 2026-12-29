using System.Collections.ObjectModel;
using System.Text;
using System.Text.RegularExpressions;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Input.Platform;
using Avalonia.Interactivity;
using Avalonia.Threading;

namespace HypuraTray;

/// <summary>Live tail of the server log, like the macOS app's log window.</summary>
public partial class LogWindow : Window
{
    /// <summary>On open, show at most this much of the end of the file.</summary>
    const int InitialTailBytes = 256 * 1024;
    /// <summary>Oldest lines are dropped past this so the list stays responsive.</summary>
    const int MaxLines = 20_000;

    static readonly Regex Ansi = new(@"\x1B\[[0-9;]*[A-Za-z]", RegexOptions.Compiled);

    ObservableCollection<string> _lines = new();
    readonly DispatcherTimer _timer = new() { Interval = TimeSpan.FromMilliseconds(500) };
    readonly Decoder _decoder = Encoding.UTF8.GetDecoder();
    readonly StringBuilder _partial = new();
    long _offset;

    public LogWindow()
    {
        InitializeComponent();
        LogList.ItemsSource = _lines;
        LogList.KeyDown += OnListKeyDown;
        _timer.Tick += (_, _) => Poll();
        Opened += (_, _) =>
        {
            Reload();
            _timer.Start();
        };
        Closed += (_, _) => _timer.Stop();
    }

    static string LogPath => TraySettings.LogPath;

    /// <summary>Re-read the tail of the file from scratch (open, clear, truncation).</summary>
    void Reload()
    {
        _decoder.Reset();
        _partial.Clear();
        _lines = new ObservableCollection<string>();
        _offset = 0;
        if (File.Exists(LogPath))
        {
            var len = new FileInfo(LogPath).Length;
            _offset = Math.Max(0, len - InitialTailBytes);
            var skipPartialFirstLine = _offset > 0;
            var text = ReadNew(len);
            if (skipPartialFirstLine && text.IndexOf('\n') is var nl and >= 0)
                text = text[(nl + 1)..];
            AddLines(text, _lines);
        }
        LogList.ItemsSource = _lines;
        UpdateStatus();
        ScrollToEndIfEnabled();
    }

    void Poll()
    {
        if (!File.Exists(LogPath))
            return;
        long len;
        try
        {
            len = new FileInfo(LogPath).Length;
        }
        catch (IOException)
        {
            return;
        }
        if (len < _offset)
        {
            Reload(); // truncated (Clear, or rotated)
            return;
        }
        if (len == _offset)
            return;

        // After a huge burst, jump to the tail rather than rendering it all.
        if (len - _offset > InitialTailBytes * 4)
        {
            Reload();
            return;
        }

        var added = new List<string>();
        AddLines(ReadNew(len), added);
        if (added.Count == 0)
            return;
        if (_lines.Count + added.Count > MaxLines)
        {
            // One reset instead of thousands of RemoveAt(0) notifications.
            _lines = new ObservableCollection<string>(_lines.Concat(added).TakeLast(MaxLines));
            LogList.ItemsSource = _lines;
        }
        else
        {
            foreach (var l in added)
                _lines.Add(l);
        }
        UpdateStatus();
        ScrollToEndIfEnabled();
    }

    /// <summary>Read bytes [_offset, len) and return the decoded text up to the last full line.</summary>
    string ReadNew(long len)
    {
        try
        {
            using var fs = new FileStream(LogPath, FileMode.Open, FileAccess.Read,
                FileShare.ReadWrite | FileShare.Delete);
            fs.Seek(_offset, SeekOrigin.Begin);
            var buf = new byte[len - _offset];
            var read = fs.ReadAtLeast(buf, buf.Length, throwOnEndOfStream: false);
            _offset += read;
            var chars = new char[_decoder.GetCharCount(buf, 0, read)];
            _decoder.GetChars(buf, 0, read, chars, 0);
            _partial.Append(chars);
        }
        catch (IOException)
        {
            return "";
        }

        // Hold back an unterminated last line until the rest of it arrives.
        var text = _partial.ToString();
        var lastNl = text.LastIndexOf('\n');
        if (lastNl < 0)
            return "";
        _partial.Clear().Append(text, lastNl + 1, text.Length - lastNl - 1);
        return text[..(lastNl + 1)];
    }

    static void AddLines(string text, ICollection<string> into)
    {
        if (text.Length == 0)
            return;
        foreach (var raw in text.TrimEnd('\n').Split('\n'))
            into.Add(Ansi.Replace(raw.TrimEnd('\r'), ""));
    }

    void UpdateStatus() => StatusText.Text = $"{_lines.Count:N0} lines · {LogPath}";

    void ScrollToEndIfEnabled()
    {
        // Null while XAML is still loading (IsChecked="True" raises the event).
        if (AutoScrollBox?.IsChecked != true || LogList == null || _lines.Count == 0)
            return;
        // After layout, so the new rows exist.
        Dispatcher.UIThread.Post(() => LogList.ScrollIntoView(_lines.Count - 1), DispatcherPriority.Background);
    }

    async void OnListKeyDown(object? sender, KeyEventArgs e)
    {
        if (e.Key != Key.C || !e.KeyModifiers.HasFlag(KeyModifiers.Control))
            return;
        var selected = LogList.Selection.SelectedIndexes
            .Where(i => i >= 0 && i < _lines.Count)
            .Order()
            .Select(i => _lines[i]);
        await CopyAsync(string.Join(Environment.NewLine, selected));
        e.Handled = true;
    }

    async Task CopyAsync(string text)
    {
        if (Clipboard is { } clipboard)
            await clipboard.SetTextAsync(text);
    }

    async void OnCopyAll(object? sender, RoutedEventArgs e) =>
        await CopyAsync(string.Join(Environment.NewLine, _lines));

    void OnClear(object? sender, RoutedEventArgs e)
    {
        try
        {
            App.Instance.Server.ClearLog();
        }
        catch (IOException ex)
        {
            StatusText.Text = "Could not clear log: " + ex.Message;
            return;
        }
        Reload();
    }

    void OnAutoScrollChanged(object? sender, RoutedEventArgs e) => ScrollToEndIfEnabled();

    void OnTopmostChanged(object? sender, RoutedEventArgs e) => Topmost = TopmostBox.IsChecked == true;

    void OnOpenInEditor(object? sender, RoutedEventArgs e) => App.OpenLogInEditor();
}
