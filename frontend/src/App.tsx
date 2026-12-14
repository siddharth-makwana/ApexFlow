import { useCallback, useEffect, useMemo, useState } from "react";
import { CssBaseline, ThemeProvider, createTheme } from "@mui/material";
import { ColorModeContext, type Mode } from "./components/shell/colorMode";
import ChatInterface from "./components/ChatInterface";
import AppErrorBoundary from "./components/AppErrorBoundary";
import AuthGate from "./components/AuthGate";

const MODE_KEY = "rag.ui.theme";

const buildTheme = (mode: Mode) =>
  createTheme({
    palette: {
      mode,
      primary: { main: mode === "dark" ? "#ff7a1a" : "#ff6a00", contrastText: "#ffffff" },
      secondary: { main: "#6c6c76" },
      background: {
        default: mode === "dark" ? "#0e0e11" : "#fafaf9",
        paper: mode === "dark" ? "#16161b" : "#ffffff",
      },
      text: {
        primary: mode === "dark" ? "#f2f2f5" : "#16161a",
        secondary: mode === "dark" ? "#9b9ba6" : "#6c6c76",
      },
      divider: mode === "dark" ? "rgba(255,255,255,0.1)" : "rgba(20,20,24,0.1)",
    },
    shape: { borderRadius: 12 },
    typography: {
      fontFamily: '"Inter", system-ui, sans-serif',
      h5: { fontFamily: '"Space Grotesk", "Inter", sans-serif', fontWeight: 700, letterSpacing: "-0.02em" },
      h6: { fontFamily: '"Space Grotesk", "Inter", sans-serif', fontWeight: 700, letterSpacing: "-0.01em" },
      subtitle1: { fontWeight: 600 },
    },
    components: {
      MuiButton: { styleOverrides: { root: { textTransform: "none", fontWeight: 600, borderRadius: 10 } } },
      MuiPaper: { styleOverrides: { root: { backgroundImage: "none" } } },
      MuiChip: { styleOverrides: { root: { fontWeight: 600 } } },
    },
  });

const App = () => {
  const [mode, setModeState] = useState<Mode>(() => {
    try {
      return localStorage.getItem(MODE_KEY) === "dark" ? "dark" : "light";
    } catch {
      return "light";
    }
  });
  const setMode = useCallback((m: Mode) => {
    setModeState(m);
    try {
      localStorage.setItem(MODE_KEY, m);
    } catch {
      /* private browsing: the choice just does not persist */
    }
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = mode;
  }, [mode]);
  const theme = useMemo(() => buildTheme(mode), [mode]);
  const ctx = useMemo(() => ({ mode, setMode }), [mode, setMode]);

  return (
    <ColorModeContext.Provider value={ctx}>
      <ThemeProvider theme={theme}>
        <CssBaseline />
        <AppErrorBoundary>
          <AuthGate>
            <ChatInterface />
          </AuthGate>
        </AppErrorBoundary>
      </ThemeProvider>
    </ColorModeContext.Provider>
  );
};

export default App;
