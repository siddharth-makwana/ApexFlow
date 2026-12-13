import { useCallback, useEffect, useState, type FormEvent, type ReactNode } from "react";
import { Alert, Box, Button, Chip, CircularProgress, Paper, Stack, TextField, Typography } from "@mui/material";
import {
  AUTH_REQUIRED_EVENT,
  currentSession,
  signIn,
  signOut,
  type AuthUser,
  type SessionState,
} from "../lib/auth";

/** Shows the app when signed in (or when the server has no sign-in), the sign-in form otherwise. */
const AuthGate = ({ children }: { children: ReactNode }) => {
  const [state, setState] = useState<SessionState | null>(null);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    currentSession()
      .then(setState)
      .catch(() => setState({ kind: "signed-out" }));
  }, []);

  useEffect(() => {
    load();
    const onRequired = () => setState({ kind: "signed-out" });
    window.addEventListener(AUTH_REQUIRED_EVENT, onRequired);
    return () => window.removeEventListener(AUTH_REQUIRED_EVENT, onRequired);
  }, [load]);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const user: AuthUser = await signIn(email.trim(), password);
      setPassword("");
      setState({ kind: "signed-in", user });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  if (state === null) {
    return (
      <Box sx={{ display: "grid", placeItems: "center", minHeight: "100vh" }}>
        <CircularProgress aria-label="Loading" />
      </Box>
    );
  }

  if (state.kind === "signed-out") {
    return (
      <Box sx={{ display: "grid", placeItems: "center", minHeight: "100vh", p: 2 }}>
        <Paper component="form" onSubmit={submit} sx={{ p: 4, width: "100%", maxWidth: 380 }} elevation={3}>
          <Stack spacing={2}>
            <Typography variant="h6">Sign in to ApexFlow</Typography>
            <Typography variant="body2" color="text.secondary">
              This demo has no public sign-up. Use the test account you were given.
            </Typography>
            {error && <Alert severity="error">{error}</Alert>}
            <TextField
              label="Email"
              type="email"
              autoComplete="username"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
              autoFocus
            />
            <TextField
              label="Password"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
            <Button type="submit" variant="contained" disabled={busy || !email || !password}>
              {busy ? "Signing in…" : "Sign in"}
            </Button>
          </Stack>
        </Paper>
      </Box>
    );
  }

  return (
    <>
      {state.kind === "signed-in" && (
        <Box sx={{ position: "fixed", top: 8, right: 12, zIndex: 2000 }}>
          <Chip
            size="small"
            label={`${state.user.email} (${state.user.role}) · Sign out`}
            onClick={async () => {
              await signOut();
              setState({ kind: "signed-out" });
            }}
          />
        </Box>
      )}
      {children}
    </>
  );
};

export default AuthGate;
