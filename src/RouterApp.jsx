import React from "react";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import App from "./App.jsx";
import DemoLab from "./pages/DemoLab.jsx";
import { ThemeProvider } from "./theme/ThemeProvider.jsx";

export default function RouterApp() {
  return (
    <ThemeProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<App />} />
          <Route path="/demo-lab" element={<DemoLab />} />
        </Routes>
      </BrowserRouter>
    </ThemeProvider>
  );
}
