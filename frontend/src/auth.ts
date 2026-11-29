import { initializeApp } from "firebase/app";
import {
  createUserWithEmailAndPassword,
  getAuth,
  signInWithEmailAndPassword,
  signOut,
  type User,
} from "firebase/auth";

const firebaseConfig = {
  apiKey: import.meta.env.VITE_FIREBASE_API_KEY || "",
  authDomain: import.meta.env.VITE_FIREBASE_AUTH_DOMAIN || "",
  projectId: import.meta.env.VITE_FIREBASE_PROJECT_ID || "",
  appId: import.meta.env.VITE_FIREBASE_APP_ID || "",
};

const configured = Boolean(firebaseConfig.apiKey && firebaseConfig.authDomain && firebaseConfig.projectId && firebaseConfig.appId);
const authInstance = configured ? getAuth(initializeApp(firebaseConfig)) : null;

export function isAuthConfigured(): boolean {
  return configured;
}
export function currentUser(): User | null {
  return authInstance?.currentUser ?? null;
}
export async function signIn(email: string, password: string): Promise<User> {
  if (!authInstance) throw new Error("Firebase Authentication has not been configured for this frontend.");
  return (await signInWithEmailAndPassword(authInstance, email, password)).user;
}
export async function signUp(email: string, password: string): Promise<User> {
  if (!authInstance) throw new Error("Firebase Authentication has not been configured for this frontend.");
  return (await createUserWithEmailAndPassword(authInstance, email, password)).user;
}
export async function signOutUser(): Promise<void> {
  if (authInstance) await signOut(authInstance);
}
export async function getToken(): Promise<string | null> {
  return authInstance?.currentUser ? authInstance.currentUser.getIdToken() : null;
}
export function onAuthState(callback: (user: User | null) => void): () => void {
  if (!authInstance) {
    callback(null);
    return () => {};
  }
  return authInstance.onAuthStateChanged(callback);
}
