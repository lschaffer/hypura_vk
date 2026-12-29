using System.Text.Json;

namespace HypuraTray;

/// <summary>Tray settings persisted in %LOCALAPPDATA%\Hypura\tray.json.</summary>
public sealed class TraySettings
{
    public string HypuraPath { get; set; } = "";
    public int Port { get; set; } = 6000;
    public int Context { get; set; } = 8192;
    /// <summary>"" = let hypura pick (auto), else f16 / q8_0 / q4_0.</summary>
    public string KvQuant { get; set; } = "";
    public int IdleTimeout { get; set; } = 1800;
    /// <summary>"" = hypura default (~/.ollama/models).</summary>
    public string ModelsDir { get; set; } = "";
    public bool AutoStartServer { get; set; } = true;

    public static string DataDir =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Hypura");

    public static string FilePath => Path.Combine(DataDir, "tray.json");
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
