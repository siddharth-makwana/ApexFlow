// Cookie-based sign-in. The server keeps the access and refresh tokens in httpOnly cookies, so this code never
// sees a token: it only calls /auth/* and reacts to 401.
export interface AuthUser {
  id: string;
  email: string;
  role: "admin" | "user";
}

const API_BASE = import.meta.env?.VITE_API_BASE_URL ?? ""; // env is undefined under the node test runner

export const AUTH_REQUIRED_EVENT = "apexflow:auth-required";

async function call(path: string, body?: unknown): Promise<Response> {
  return fetch(`${API_BASE}${path}`, {
    method: body === undefined && path === "/auth/me" ? "GET" : "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json", "X-Request-ID": crypto.randomUUID() },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

/** Silently renew the short-lived access cookie with the refresh cookie. True when a new one was issued. */
let refreshing: Promise<boolean> | null = null;
export function refreshSession(): Promise<boolean> {
  if (!refreshing) {
    refreshing = call("/auth/refresh", {})
      .then((r) => r.ok)
      .catch(() => false)
      .finally(() => {
        refreshing = null;
      });
  }
  return refreshing;
}

/** fetch() that renews the session once on 401 and retries, then tells the app to show the sign-in form. */
export async function authFetch(input: string, init: RequestInit = {}): Promise<Response> {
  const withCreds = { ...init, credentials: "include" as RequestCredentials };
  let response = await fetch(input, withCreds);
  if (response.status === 401 && (await refreshSession())) {
    response = await fetch(input, withCreds);
  }
  if (response.status === 401 && typeof window !== "undefined") window.dispatchEvent(new Event(AUTH_REQUIRED_EVENT));
  return response;
}

export type SessionState =
  | { kind: "open" } // server has no sign-in (local development): just show the app
  | { kind: "signed-in"; user: AuthUser }
  | { kind: "signed-out" };

export async function currentSession(): Promise<SessionState> {
  let r = await call("/auth/me");
  if (r.status === 404) return { kind: "open" };
  if (r.status === 401 && (await refreshSession())) r = await call("/auth/me");
  if (!r.ok) return { kind: "signed-out" };
  return { kind: "signed-in", user: (await r.json()).user as AuthUser };
}

export async function signIn(email: string, password: string): Promise<AuthUser> {
  const r = await call("/auth/login", { email, password });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const wait = r.headers.get("Retry-After");
    throw new Error(
      r.status === 429
        ? `Too many attempts. Try again in ${wait ?? "a few"} seconds.`
        : (body.error ?? "Sign-in failed"),
    );
  }
  return body.user as AuthUser;
}

export async function signOut(): Promise<void> {
  await call("/auth/logout", {}).catch(() => undefined);
}
