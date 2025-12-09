import { useContext } from "react";
import { ThemeContext } from "./ThemeContext.js";

export const useThemeMode = () => useContext(ThemeContext);
