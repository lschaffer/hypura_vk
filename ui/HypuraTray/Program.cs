using Avalonia;

namespace HypuraTray;

internal static class Program
{
    [STAThread]
    public static void Main(string[] args)
    {
        // Single instance per user session.
        using var mutex = new Mutex(true, @"Local\HypuraTray", out bool created);
        if (!created)
            return;

        BuildAvaloniaApp().StartWithClassicDesktopLifetime(args);
        GC.KeepAlive(mutex);
    }

    public static AppBuilder BuildAvaloniaApp() =>
        AppBuilder.Configure<App>().UsePlatformDetect().LogToTrace();
}
