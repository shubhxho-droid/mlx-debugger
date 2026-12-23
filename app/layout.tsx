import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MLX — A visual tribute",
  description:
    "Explore unified memory, lazy evaluation and dynamic graphs through three interactive sculptures inspired by Apple’s MLX.",
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
