interface GoogleCredentialResponse { credential: string; }
interface GoogleIdentity {
  accounts: { id: {
    initialize(options: { client_id: string; callback: (response: GoogleCredentialResponse) => void; auto_select?: boolean }): void;
    renderButton(element: HTMLElement, options: { theme: string; size: string; shape: string; text: string; width?: number }): void;
    disableAutoSelect(): void;
  } };
}
declare global { interface Window { google?: GoogleIdentity; } }

const CLIENT_ID = import.meta.env.VITE_GOOGLE_OAUTH_CLIENT_ID || "";
const SESSION_KEY = "researcher_google_id_token";
const callbacks = new Set<(token: string | null) => void>();
let currentToken: string | null = sessionStorage.getItem(SESSION_KEY);
let expiryTimer: number | undefined;

function tokenExpiry(token: string): number {
  try {
    const payload = JSON.parse(atob(token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/"))) as { exp?: number };
    return typeof payload.exp === "number" ? payload.exp * 1000 : 0;
  } catch { return 0; }
}
function clearExpiredToken(): void {
  if (currentToken && tokenExpiry(currentToken) <= Date.now()) {
    currentToken = null;
    sessionStorage.removeItem(SESSION_KEY);
  }
}
function emit(): void { callbacks.forEach((callback) => callback(currentToken)); }
function setToken(token: string): void {
  currentToken = token;
  sessionStorage.setItem(SESSION_KEY, token);
  if (expiryTimer) window.clearTimeout(expiryTimer);
  const expiresAt = tokenExpiry(token);
  if (expiresAt) expiryTimer = window.setTimeout(() => signOutUser(), Math.max(0, expiresAt - Date.now()));
  emit();
}
export function isAuthConfigured(): boolean { return Boolean(CLIENT_ID); }
export function currentToken(): string | null { clearExpiredToken(); return currentToken; }
export function onAuthState(callback: (token: string | null) => void): () => void {
  clearExpiredToken();
  callbacks.add(callback);
  callback(currentToken);
  return () => callbacks.delete(callback);
}
export function signOutUser(): void {
  currentToken = null;
  sessionStorage.removeItem(SESSION_KEY);
  if (expiryTimer) window.clearTimeout(expiryTimer);
  window.google?.accounts.id.disableAutoSelect();
  emit();
}
export function renderGoogleButton(element: HTMLElement): void {
  if (!CLIENT_ID) return;
  const render = () => {
    if (!window.google) return;
    window.google.accounts.id.initialize({
      client_id: CLIENT_ID,
      callback: (response) => { if (response.credential) setToken(response.credential); },
      auto_select: false,
    });
    window.google.accounts.id.renderButton(element, { theme: "outline", size: "large", shape: "pill", text: "signin_with", width: 280 });
  };
  if (window.google) render();
  else {
    const script = document.querySelector<HTMLScriptElement>('script[src="https://accounts.google.com/gsi/client"]');
    if (script) script.addEventListener("load", render, { once: true });
  }
}
export async function getToken(): Promise<string | null> { return currentToken(); }
