import { createContext, useContext } from "react";

export type Mode = "light" | "dark";

export const ColorModeContext = createContext<{ mode: Mode; setMode: (m: Mode) => void }>({
  mode: "light",
  setMode: () => undefined,
});

export const useColorMode = () => useContext(ColorModeContext);
