import { afterEach, describe, expect, it, vi } from "vitest";
import { apiRequest } from "./client";

afterEach(() => vi.unstubAllGlobals());
describe("HTTP client", () => {
  it("marks a lost mutation response body as uncertain", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue({
          text: () => Promise.reject(new TypeError("Stream interrupted")),
        }),
    );
    await expect(
      apiRequest("/api/example", { method: "PUT" }),
    ).rejects.toMatchObject({
      status: 0,
      message: expect.stringContaining("尚未确认"),
    });
  });
  it("returns a successful JSON envelope", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          new Response(JSON.stringify({ ok: true, value: 3 }), { status: 200 }),
        ),
    );
    await expect(
      apiRequest<{ value: number }>("/api/example"),
    ).resolves.toMatchObject({ value: 3 });
  });
  it("rejects ok=false business responses even with HTTP 200", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ ok: false, error: "invalid config" }), {
          status: 200,
        }),
      ),
    );
    await expect(apiRequest("/api/example")).rejects.toMatchObject({
      name: "ApiError",
      message: "invalid config",
      status: 200,
      payload: { ok: false, error: "invalid config" },
    });
  });
  it("merges structured headers without dropping JSON content type", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response('{"ok":true}'));
    vi.stubGlobal("fetch", fetchMock);
    await apiRequest("/api/example", {
      headers: new Headers({ "X-Test": "yes" }),
    });
    const headers = fetchMock.mock.calls[0][1].headers as Headers;
    expect(headers.get("content-type")).toBe("application/json");
    expect(headers.get("x-test")).toBe("yes");
  });
  it("preserves supplied content types and structured HTTP errors", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(
        new Response('{"ok":false,"error":"conflict"}', { status: 409 }),
      );
    vi.stubGlobal("fetch", fetchMock);
    await expect(
      apiRequest("/api/example", { headers: [["Content-Type", "text/plain"]] }),
    ).rejects.toMatchObject({ status: 409, message: "conflict" });
    expect(fetchMock.mock.calls[0][1].headers.get("content-type")).toBe(
      "text/plain",
    );
  });
  it("reports uncertain mutations without retrying", async () => {
    const fetchMock = vi
      .fn()
      .mockRejectedValue(new TypeError("Failed to fetch"));
    vi.stubGlobal("fetch", fetchMock);
    await expect(
      apiRequest("/api/example", { method: "POST" }),
    ).rejects.toMatchObject({
      status: 0,
      message: expect.stringContaining("尚未确认"),
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("keeps responses without ok valid by default", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn()
        .mockResolvedValueOnce(new Response('{"value":3}'))
        .mockResolvedValueOnce(new Response(null, { status: 204 })),
    );
    await expect(apiRequest("/api/example", { method: "POST" })).resolves.toEqual({
      value: 3,
    });
    await expect(apiRequest("/api/example", { method: "DELETE" })).resolves.toEqual({});
  });
});

describe("strict command responses", () => {
  const command = { method: "POST", requireOk: true };

  it.each([
    "",
    "null",
    "true",
    "1",
    '"accepted"',
    '[{"ok":true}]',
    '{"ok":',
    "{}",
    '{"message":"accepted"}',
    '{"ok":"true"}',
    '{"ok":null}',
  ])("marks an unconfirmed success body %j as uncertain", async (body) => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(body));
    vi.stubGlobal("fetch", fetchMock);
    await expect(apiRequest("/api/example", command)).rejects.toMatchObject({
      name: "ApiError",
      status: 0,
      message: expect.stringContaining("尚未确认"),
      payload: null,
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it.each([200, 409])("preserves business rejections with HTTP %i", async (status) => {
    const payload = { ok: false, error: "invalid config", preflight: { ok: false } };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json(payload, { status })));
    await expect(apiRequest("/api/example", command)).rejects.toMatchObject({
      status,
      message: payload.error,
      payload,
    });
  });

  it("returns all partial batch details when ok is true", async () => {
    const payload = {
      ok: true,
      queued_count: 1,
      requested_count: 2,
      failures: [{ index: 1, error: "invalid config" }],
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json(payload)));
    await expect(apiRequest("/api/example", command)).resolves.toEqual(payload);
  });
});

describe("Request inputs", () => {
  const url = "https://example.test/api/example";

  it("treats a disconnected Request POST as uncertain without retrying", async () => {
    const fetchMock = vi.fn().mockRejectedValue(new TypeError("offline"));
    vi.stubGlobal("fetch", fetchMock);
    const request = new Request(url, { method: "POST" });
    await expect(apiRequest(request)).rejects.toMatchObject({ status: 0 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("honors the request signal and explicit signal and method overrides", async () => {
    const controller = new AbortController();
    const request = new Request(url, { method: "POST", signal: controller.signal });
    controller.abort();
    const error = new TypeError("fetch failed");
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(error));
    await expect(apiRequest(request)).rejects.toBe(error);
    const signal = new AbortController().signal;
    await expect(apiRequest(request, { signal })).rejects.toMatchObject({ status: 0 });
    await expect(apiRequest(request, { signal, method: "GET" })).rejects.toBe(error);
  });

  it("merges request headers with case-insensitive init overrides", async () => {
    const request = new Request(url, {
      headers: { "Content-Type": "text/plain", "X-Test": "old", "X-Keep": "yes" },
    });
    const fetchMock = vi.fn().mockResolvedValue(new Response('{"ok":true}'));
    vi.stubGlobal("fetch", fetchMock);
    await apiRequest(request, { headers: [["x-test", "new"]] });
    const headers = fetchMock.mock.calls[0][1].headers as Headers;
    expect(headers.get("content-type")).toBe("text/plain");
    expect(headers.get("x-keep")).toBe("yes");
    expect(headers.get("x-test")).toBe("new");
    expect(request.headers.get("x-test")).toBe("old");
  });
});
