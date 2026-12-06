"use client";

import { Activity, BookOpen, Gauge, LayoutDashboard, LogOut, MessageSquareText, Search, Users } from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect } from "react";
import { useAuth } from "@/lib/auth";

const NAV: { href: string; label: string; icon: typeof Activity; hideFor?: string[] }[] = [
  { href: "/", label: "Dashboard", icon: LayoutDashboard },
  { href: "/patients", label: "Patients", icon: Users },
  { href: "/chat", label: "AI Assistant", icon: MessageSquareText },
  { href: "/search", label: "Search", icon: Search },
  { href: "/knowledge", label: "Knowledge base", icon: BookOpen },
  { href: "/quality", label: "Model quality", icon: Gauge, hideFor: ["patient"] },
];

export default function AppLayout({ children }: { children: React.ReactNode }) {
  const { user, loading, logout } = useAuth();
  const router = useRouter();
  const path = usePathname();

  useEffect(() => {
    if (!loading && !user) router.replace("/login");
  }, [loading, user, router]);

  if (loading || !user) {
    return <div className="flex min-h-screen items-center justify-center text-sm text-muted">Loading…</div>;
  }

  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <aside className="flex shrink-0 items-center gap-1 overflow-x-auto border-b border-border bg-surface px-3 py-2 md:w-60 md:flex-col md:items-stretch md:border-b-0 md:border-r md:px-3 md:py-5">
        <div className="mr-3 flex items-center gap-2 px-2 md:mb-6 md:mr-0">
          <Activity className="size-5 text-accent" />
          <span className="whitespace-nowrap font-semibold">HealthAssist AI</span>
        </div>
        {NAV.filter((n) => !n.hideFor?.includes(user.role)).map(({ href, label, icon: Icon }) => {
          const active = href === "/" ? path === "/" : path.startsWith(href);
          return (
            <Link key={href} href={href}
              className={`flex items-center gap-2.5 whitespace-nowrap rounded-lg px-3 py-2 text-sm ${active ? "bg-accent-soft font-medium text-accent" : "text-muted hover:bg-surface-2 hover:text-text"}`}>
              <Icon className="size-4" /> <span className="hidden sm:inline">{label}</span>
            </Link>
          );
        })}
        <div className="ml-auto md:mt-auto md:ml-0">
          <div className="hidden px-3 pb-2 md:block">
            <div className="truncate text-sm font-medium">{user.full_name}</div>
            <div className="text-xs capitalize text-muted">{user.role}</div>
          </div>
          <button onClick={() => logout().then(() => router.replace("/login"))}
            className="flex items-center gap-2 rounded-lg px-3 py-2 text-sm text-muted hover:bg-surface-2 hover:text-text">
            <LogOut className="size-4" /> <span className="hidden sm:inline">Sign out</span>
          </button>
        </div>
      </aside>
      <main className="min-w-0 flex-1 px-4 py-6 md:px-8">{children}</main>
    </div>
  );
}
