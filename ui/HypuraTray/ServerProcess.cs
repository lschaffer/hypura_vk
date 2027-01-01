using System.Diagnostics;
using System.Globalization;

namespace HypuraTray;

/// <summary>Owns the `hypura serve` child process and its log file.</summary>
public sealed class ServerProcess : IDisposable
{
    readonly JobObject _job = new();
    readonly object _logLock = new();
    Process? _proc;
    StreamWriter? _log;
    bool _stopping;
    bool _disposed;

    public bool IsRunning => _proc is { HasExited: false };

    /// <summary>Set when the server exited without Stop() or failed to start.</summary>
    public string? LastError { get; private set; }

    public bool Start(TraySettings s)
    {
        if (IsRunning)
            return true;

        LastError = null;
        _stopping = false;
        OpenLog();

        var exe = s.ResolveHypuraPath();
        var psi = new ProcessStartInfo(exe)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            // The registry also scans the working directory for GGUFs unless it
            // is $HOME, so run from the profile dir rather than wherever we are.
            WorkingDirectory = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        };
        foreach (var a in BuildArgs(s))
            psi.ArgumentList.Add(a);
        psi.Environment["NO_COLOR"] = "1";

        Log($"--- {DateTime.Now:yyyy-MM-dd HH:mm:ss} starting: \"{exe}\" {string.Join(' ', psi.ArgumentList)}");
        Process p;
        try
        {
            p = Process.Start(psi) ?? throw new InvalidOperationException("Process.Start returned null");
        }
        catch (Exception e)
        {
            LastError = $"Failed to start {exe}: {e.Message}";
            Log("--- " + LastError);
            return false;
        }

        _job.Assign(p);
        p.OutputDataReceived += (_, e) => { if (e.Data != null) Log(e.Data); };
        p.ErrorDataReceived += (_, e) => { if (e.Data != null) Log(e.Data); };
        p.EnableRaisingEvents = true;
        p.Exited += (_, _) =>
        {
            Log($"--- {DateTime.Now:yyyy-MM-dd HH:mm:ss} server exited with code {p.ExitCode}");
            if (!_stopping)
                LastError = $"Server exited unexpectedly (code {p.ExitCode}); see log";
        };
        p.BeginOutputReadLine();
        p.BeginErrorReadLine();
        _proc = p;
        return true;
    }

    public void Stop()
    {
        var p = _proc;
        _proc = null;
        if (p == null)
            return;
        _stopping = true;
        try
        {
            if (!p.HasExited)
            {
                p.Kill(entireProcessTree: true);
                p.WaitForExit(5000);
            }
        }
        catch (InvalidOperationException)
        {
            // Already gone.
        }
        p.Dispose();
    }

    static IEnumerable<string> BuildArgs(TraySettings s)
    {
        var inv = CultureInfo.InvariantCulture;
        yield return "serve";
        yield return "--host";
        yield return "127.0.0.1";
        yield return "--port";
        yield return s.Port.ToString(inv);
        yield return "--context";
        yield return s.Context.ToString(inv);
        yield return "--idle-timeout";
        yield return s.IdleTimeout.ToString(inv);
        if (!string.IsNullOrWhiteSpace(s.KvQuant))
        {
            yield return "--kv-quant";
            yield return s.KvQuant;
        }
        if (!string.IsNullOrWhiteSpace(s.Batch))
        {
            yield return "--batch";
            yield return s.Batch;
        }
        var modelsDir = s.ResolveModelsDir();
        if (modelsDir != "")
        {
            yield return "--models-dir";
            yield return modelsDir;
        }
    }

    void OpenLog()
    {
        lock (_logLock)
        {
            if (_log != null)
                return;
            Directory.CreateDirectory(Path.GetDirectoryName(TraySettings.LogPath)!);
            var fs = new FileStream(TraySettings.LogPath, FileMode.Append, FileAccess.Write,
                FileShare.ReadWrite | FileShare.Delete);
            _log = new StreamWriter(fs) { AutoFlush = true };
        }
    }

    /// <summary>Truncate the log file; keeps logging if the server is running.</summary>
    public void ClearLog()
    {
        lock (_logLock)
        {
            var wasOpen = _log != null;
            _log?.Dispose();
            _log = null;
            Directory.CreateDirectory(Path.GetDirectoryName(TraySettings.LogPath)!);
            using (new FileStream(TraySettings.LogPath, FileMode.Create, FileAccess.Write,
                       FileShare.ReadWrite | FileShare.Delete)) { }
            if (wasOpen)
                OpenLog();
        }
    }

    void Log(string line)
    {
        lock (_logLock)
            _log?.WriteLine(line);
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        Stop();
        lock (_logLock)
        {
            _log?.Dispose();
            _log = null;
        }
        _job.Dispose();
    }
}
