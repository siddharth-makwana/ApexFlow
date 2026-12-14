import { createContext, useContext } from "react";
import type { AuthUser } from "../../lib/auth";

export const AuthContext = createContext<{ user: AuthUser | null; signOut: () => Promise<void> }>({
  user: null,
  signOut: async () => undefined,
});

export const useAuth = () => useContext(AuthContext);
