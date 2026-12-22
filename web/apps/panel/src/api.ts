/** Thin client for the control API. Every call carries the bearer token and a timeout. */

import { errorMessage } from "./helpers";
import {
  type BrainStatus,
  type HomeStatus,
  isRecord,
  parseBrain,
  parseHome,
  parseRooms,
  parseSession,
  parseSessions,
  parseTranscript,
  type Room,
  type SessionStatus,
  type TranscriptPage,
} from "./model";

const TIMEOUT_MS = 8000;

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export interface JoinRequest {
  platform: string;
  url: string;
  goal?: string; // the meeting in words, found on the page ("Ana's table")
  mode: "meeting" | "resident";
  eagerness: number;
}

export class Api {
  /**
   * @param base absolute URL of the API root, e.g. https://host/v1/
   * @param getToken read at call time so a new token takes effect immediately
   * @param onUnauthorized called once per 401 response
   */
  constructor(
    private readonly base: URL,
    private readonly getToken: () => string,
    private readonly onUnauthorized: () => void,
  ) {}

  private async request(method: string, path: string, body?: unknown): Promise<unknown> {
    const headers: Record<string, string> = { Authorization: `Bearer ${this.getToken()}` };
    const init: RequestInit = {
      method,
      headers,
      cache: "no-store",
      signal: AbortSignal.timeout(TIMEOUT_MS),
    };
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(body);
    }
    let response: Response;
    try {
      response = await fetch(new URL(path, this.base), init);
    } catch (err) {
      const timedOut = err instanceof DOMException && err.name === "TimeoutError";
      throw new ApiError(
        0,
        timedOut ? "the service did not answer in time" : "cannot reach the service",
      );
    }
    const parsed: unknown = await response.json().catch(() => null);
    if (response.status === 401) {
      this.onUnauthorized();
      throw new ApiError(401, "unauthorized");
    }
    if (!response.ok) throw new ApiError(response.status, errorMessage(parsed, response.status));
    return parsed;
  }

  async rooms(): Promise<{ rooms: Room[]; platforms: string[] }> {
    return parseRooms(await this.request("GET", "rooms"));
  }

  async sessions(): Promise<SessionStatus[]> {
    return parseSessions(await this.request("GET", "sessions"));
  }

  async history(): Promise<SessionStatus[]> {
    return parseSessions(await this.request("GET", "history"));
  }

  async transcript(id: string, since: number): Promise<TranscriptPage> {
    const path = `sessions/${encodeURIComponent(id)}/transcript?since=${since}`;
    return parseTranscript(await this.request("GET", path));
  }

  async join(req: JoinRequest): Promise<SessionStatus | null> {
    return parseSession(await this.request("POST", "sessions", req));
  }

  async patch(
    id: string,
    change: {
      eagerness?: number;
      muted?: boolean;
      interruptible?: boolean;
      pause_after_s?: number;
      palette?: string;
    },
  ): Promise<SessionStatus | null> {
    return parseSession(await this.request("PATCH", `sessions/${encodeURIComponent(id)}`, change));
  }

  async home(change?: { enabled: boolean }): Promise<HomeStatus> {
    return parseHome(await this.request(change ? "PATCH" : "GET", "home", change));
  }

  async brain(change?: { use: string }): Promise<BrainStatus> {
    return parseBrain(await this.request(change ? "PATCH" : "GET", "brain", change));
  }

  async speak(id: string): Promise<void> {
    await this.request("POST", `sessions/${encodeURIComponent(id)}/speak`);
  }

  async hush(id: string): Promise<void> {
    await this.request("POST", `sessions/${encodeURIComponent(id)}/hush`);
  }

  async notes(id: string, channel: string, kind: "summary" | "transcript" | "both"): Promise<void> {
    await this.request("POST", `sessions/${encodeURIComponent(id)}/notes`, { channel, kind });
  }

  /** Switch the meeting app's mic back on; false when the platform could not. */
  async unmuteInCall(id: string): Promise<boolean> {
    const body = await this.request("POST", `sessions/${encodeURIComponent(id)}/unmute-in-call`);
    return isRecord(body) && body.ok === true;
  }

  async leave(id: string): Promise<void> {
    await this.request("DELETE", `sessions/${encodeURIComponent(id)}`);
  }
}
