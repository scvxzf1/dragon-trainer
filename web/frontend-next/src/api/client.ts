export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly payload: unknown,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

type ApiEnvelope = {
  ok?: boolean;
  error?: string;
};

type ApiRequestInit = RequestInit & {
  requireOk?: boolean;
};

function uncertainResult(reason: string) {
  return new ApiError(
    `${reason}，操作结果尚未确认。请先刷新对应记录核对服务器状态，再决定是否重试。`,
    0,
    null,
  );
}

export async function apiRequest<T>(
  input: RequestInfo | URL,
  { requireOk, ...init }: ApiRequestInit = {},
): Promise<T> {
  const request = input instanceof Request ? input : undefined;
  const method = init.method ?? request?.method ?? "GET";
  const signal = init.signal === undefined ? request?.signal : init.signal;
  const headers = new Headers(request?.headers);
  if (init.headers) {
    new Headers(init.headers).forEach((value, name) => headers.set(name, value));
  }
  if (!headers.has("Content-Type") && !(init.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  let response: Response;
  let text: string;
  try {
    response = await fetch(input, { ...init, headers });
    text = await response.text();
  } catch (error) {
    if (signal?.aborted || /^(GET|HEAD)$/i.test(method)) throw error;
    throw uncertainResult("连接中断");
  }

  let payload: unknown = {};
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      if (requireOk && response.ok) throw uncertainResult("响应格式异常");
      throw new ApiError(text, response.status, text);
    }
  }

  const envelope =
    payload !== null && typeof payload === "object" && !Array.isArray(payload)
      ? (payload as ApiEnvelope)
      : undefined;
  if (!response.ok || envelope?.ok === false) {
    throw new ApiError(
      envelope?.error ||
        `${response.status}: ${response.statusText || "HTTP error"}`,
      response.status,
      payload,
    );
  }
  if (requireOk && envelope?.ok !== true) throw uncertainResult("响应格式异常");

  return payload as T;
}
