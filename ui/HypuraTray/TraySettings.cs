using System.Text.Json;

namespace HypuraTray;

/// <summary>Tray settings persisted in %LOCALAPPDATA%\Hypura\tray.json.</summary>
public sealed class TraySettings
{
    public string HypuraPath { get; set; } = "";
    /// <summary>8700, not 6000: browsers refuse port 6000 (ERR_UNSAFE_PORT), which
    /// would block the web dashboard; 8600 is left to scripts/pod_tunnel.ps1.
    /// Existing tray.json files keep their port.</summary>
    public int Port { get; set; } = 8700;
    public int Context { get; set; } = 8192;
    /// <summary>"" = let hypura pick (auto), else f16 / q8_0 / q4_0.</summary>
    public string KvQuant { get; set; } = "";
    public int IdleTimeout { get; set; } = 1800;
    /// <summary>Prefill batch: "" = auto (from GPU memory and context), else 512-4096.</summary>
    public string Batch { get; set; } = "";
    /// <summary>"" = hypura default (~/.ollama/models).</summary>
    public string ModelsDir { get; set; } = "";
    public bool AutoStartServer { get; set; } = true;

    public static string DataDir =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Hypura");

    public static string FilePath => Path.Combine(DataDir, "tray.json");

    /// <summary>Ports Chrome, Edge and Firefox refuse to open (ERR_UNSAFE_PORT).</summary>
    static readonly HashSet<int> BrowserBlockedPorts =
    [
        1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77, 79, 87, 95,
        101, 102, 103, 104, 109, 110, 111, 113, 115, 117, 119, 123, 135, 137, 139, 143, 161,
        179, 389, 427, 465, 512, 513, 514, 515, 526, 530, 531, 532, 540, 548, 554, 556, 563,
        587, 601, 636, 989, 990, 993, 995, 1719, 1720, 1723, 2049, 3659, 4045, 4190, 5060,
        5061, 6000, 6566, 6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080,
    ];

    public static bool IsBrowserBlockedPort(int port) => BrowserBlockedPorts.Contains(port);
    public static string LogPath => Path.Combine(DataDir, "logs", "hypura.log");

    static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true };

    public static TraySettings Load()
    {
        try
        {
            if (File.Exists(FilePath))
                return JsonSerializer.Deserialize<TraySettings>(File.ReadAllText(FilePath), JsonOpts) ?? new();
        }
        catch
        {
            // Corrupt file: fall back to defaults; the next Save overwrites it.
        }
        return new();
    }

    public void Save()
    {
        Directory.CreateDirectory(DataDir);
        File.WriteAllText(FilePath, JsonSerializer.Serialize(this, JsonOpts));
    }

    public TraySettings Clone() => (TraySettings)MemberwiseClone();

    /// <summary>
    /// Explicit setting, else hypura.exe next to the tray, else the nearest
    /// <c>target\release\hypura.exe</c> above the tray (dev checkout), else PATH.
    /// </summary>
    public string ResolveHypuraPath()
    {
        if (!string.IsNullOrWhiteSpace(HypuraPath))
            return HypuraPath;

        var besideTray = Path.Combine(AppContext.BaseDirectory, "hypura.exe");
        if (File.Exists(besideTray))
            return besideTray;

        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "target", "release", "hypura.exe");
            if (File.Exists(candidate))
                return candidate;
        }
        return "hypura.exe";
    }

    /// <summary>
    /// Explicit setting, else a <c>models</c> folder next to hypura.exe (what
    /// `hypura list` finds when run from there), else none.
    /// </summary>
    public string ResolveModelsDir()
    {
        if (!string.IsNullOrWhiteSpace(ModelsDir))
            return ModelsDir;
        var exeDir = Path.GetDirectoryName(Path.GetFullPath(ResolveHypuraPath()));
        var besideExe = exeDir == null ? null : Path.Combine(exeDir, "models");
        return besideExe != null && Directory.Exists(besideExe) ? besideExe : "";
    }
}
