import { parseGenerationRunId } from "@/lib/schemas";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(message: string, readonly status?: number, readonly runId?: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function responseMessage(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (typeof body === "object" && body !== null && "detail" in body) {
      const detail = body.detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) return detail.map((item) => item.msg).filter(Boolean).join(", ");
    }
  } catch {
    // Fall back to a status-based message for non-JSON API/proxy responses.
  }
  return "The request failed. Please try again.";
}

export async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API_BASE_URL + path, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...init?.headers,
    },
  });

  if (!response.ok) {
    throw new ApiError(
      await responseMessage(response),
      response.status,
      response.headers.get("X-Generation-Run-ID") ?? undefined,
    );
  }

  if (response.status === 204) return undefined as T;
  const body: unknown = await response.json();
  if (path.endsWith("/generate-questions")) {
    parseGenerationRunId(body, response.headers.get("X-Generation-Run-ID"));
  }
  return body as T;
}

export function uploadRequest<T>(
  path: string,
  file: File,
  onProgress: (percentage: number) => void,
): Promise<T> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", API_BASE_URL + path);
    request.responseType = "json";

    request.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
      }
    };
    request.onerror = () => reject(new ApiError("Could not connect to the API. Check that the backend is running."));
    request.onabort = () => reject(new ApiError("The upload was cancelled."));
    request.onload = () => {
      const body = request.response as unknown;
      if (request.status < 200 || request.status >= 300) {
        const detail =
          typeof body === "object" && body !== null && "detail" in body
            ? (body as { detail?: unknown }).detail
            : undefined;
        reject(new ApiError(typeof detail === "string" ? detail : "The upload could not be completed.", request.status));
        return;
      }
      resolve(body as T);
    };

    const data = new FormData();
    data.append("file", file);
    request.send(data);
  });
}
