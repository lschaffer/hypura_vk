using System.Text;
using System.Text.Json.Nodes;

namespace HypuraTray;

/// <summary>Thin client for the hypura HTTP API on 127.0.0.1.</summary>
public sealed class HypuraClient
{
    readonly HttpClient _http = new() { Timeout = TimeSpan.FromSeconds(15) };

    public int Port { get; set; }

    public string BaseUrl => $"http://127.0.0.1:{Port}";

    string Url(string path) => BaseUrl + path;

    public async Task<bool> IsUpAsync()
    {
        try
        {
            using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(700));
            using var r = await _http.GetAsync(Url("/api/version"), cts.Token);
            return r.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    public async Task<JsonObject?> GetStatusAsync() =>
        JsonNode.Parse(await _http.GetStringAsync(Url("/api/hypura/status"))) as JsonObject;

    public async Task<List<string>> GetModelNamesAsync()
    {
        var tags = JsonNode.Parse(await _http.GetStringAsync(Url("/api/tags")));
        return (tags?["models"] as JsonArray ?? [])
            .Select(m => Json.Str(m?["name"]))
            .OfType<string>()
            .OrderBy(n => n, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    /// <summary>Returns null on success, else the server's error message.</summary>
    public async Task<string?> UnloadAsync()
    {
        using var r = await _http.PostAsync(Url("/api/hypura/unload"), null);
        if (r.IsSuccessStatusCode)
            return null;
        var body = JsonNode.Parse(await r.Content.ReadAsStringAsync());
        return Json.Str(body?["error"]) ?? $"HTTP {(int)r.StatusCode}";
    }

    public async Task<JsonObject> GetProfilesAsync()
    {
        var body = JsonNode.Parse(await _http.GetStringAsync(Url("/api/hypura/profiles")));
        return body?["profiles"] as JsonObject ?? new JsonObject();
    }

    public async Task SaveProfileAsync(JsonObject profile)
    {
        using var r = await _http.PostAsync(Url("/api/hypura/profiles"), JsonContent(profile));
        r.EnsureSuccessStatusCode();
    }

    public async Task DeleteProfileAsync(string model)
    {
        using var req = new HttpRequestMessage(HttpMethod.Delete, Url("/api/hypura/profiles"))
        {
            Content = JsonContent(new JsonObject { ["model"] = model }),
        };
        using var r = await _http.SendAsync(req);
        r.EnsureSuccessStatusCode();
    }

    static StringContent JsonContent(JsonNode body) =>
        new(body.ToJsonString(), Encoding.UTF8, "application/json");
}

internal static class Json
{
    public static string? Str(JsonNode? n) =>
        n is JsonValue v && v.TryGetValue<string>(out var s) ? s : null;

    public static double? Num(JsonNode? n) =>
        n is JsonValue v && v.TryGetValue<double>(out var d) ? d : null;
}
