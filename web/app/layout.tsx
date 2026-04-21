import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Machine Learning Loss Optimization",
  description: "Compare Gradient Descent vs Newton's Method for MSE minimization"
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
