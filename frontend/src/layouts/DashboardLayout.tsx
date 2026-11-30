import React, { useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import {
  Activity,
  AudioLines,
  BookOpen,
  Cpu,
  Footprints,
  GitBranch,
  History,
  Home,
  LayoutDashboard,
  Menu,
  PenTool,
  Settings,
  X,
} from 'lucide-react';
import { useSubject } from '../hooks/useSubject';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: Home },
  { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/voice', label: 'Voice Analysis', icon: AudioLines },
  { to: '/handwriting', label: 'Handwriting & Tremor', icon: PenTool },
  { to: '/gait', label: 'Gait & Pose', icon: Footprints },
  { to: '/fusion', label: 'Multimodal Fusion', icon: Cpu },
  { to: '/history', label: 'Assessment History', icon: History },
  { to: '/research', label: 'Research & Models', icon: BookOpen },
  { to: '/models', label: 'Model Lifecycle', icon: GitBranch },
  { to: '/settings', label: 'Settings & Privacy', icon: Settings },
];

export const DashboardLayout: React.FC = () => {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const { subjectCode, setSubjectCode } = useSubject();
  const [draftCode, setDraftCode] = useState(subjectCode);
  const location = useLocation();

  const applySubject = (e: React.FormEvent) => {
    e.preventDefault();
    setSubjectCode(draftCode);
  };

  return (
    <div className="min-h-screen flex bg-[#040814] text-slate-100">
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/65 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-68 transform transition-transform duration-200 lg:static lg:translate-x-0 border-r border-cyan-500/15 bg-[#060c1d]/95 backdrop-blur-xl flex flex-col ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="px-5 py-5 border-b border-slate-800/80 flex items-center justify-between">
          <NavLink to="/" className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-400 via-blue-500 to-purple-600 flex items-center justify-center shadow-lg shadow-cyan-500/25">
              <Activity className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="font-display font-bold tracking-tight text-white text-base">
                NEUROTRACE <span className="text-cyan-400">X</span>
              </div>
              <div className="text-[10px] uppercase tracking-widest text-slate-400">
                Biomedical AI Lab
              </div>
            </div>
          </NavLink>
          <button
            type="button"
            className="lg:hidden text-slate-400 hover:text-white"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              onClick={() => setSidebarOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-all ${
                  isActive
                    ? 'bg-gradient-to-r from-cyan-500/20 to-blue-600/15 text-cyan-300 border border-cyan-400/30 shadow-sm'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/45 border border-transparent'
                }`
              }
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="p-4 border-t border-slate-800/80 space-y-2.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
            Active Participant ID
          </div>
          <form onSubmit={applySubject} className="flex gap-1.5">
            <input
              type="text"
              value={draftCode}
              onChange={(e) => setDraftCode(e.target.value)}
              aria-label="Participant subject code"
              className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900/90 border border-slate-700/80 text-xs font-mono text-cyan-200 focus:outline-none focus:border-cyan-400"
            />
            <button
              type="submit"
              className="px-2.5 py-1.5 rounded-lg bg-blue-600/30 hover:bg-blue-600/45 border border-blue-400/30 text-xs font-medium text-blue-200 cursor-pointer"
            >
              Set
            </button>
          </form>
          <div className="text-[10px] text-slate-500 leading-tight">
            Research prototype only. Not for clinical diagnosis.
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-[#050a18]/85 backdrop-blur-md px-4 sm:px-6 py-3 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <button
              type="button"
              className="lg:hidden p-2 rounded-lg bg-slate-900 border border-slate-800 text-slate-300"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="text-xs text-slate-400">
              Route:{' '}
              <span className="font-mono text-cyan-300">{location.pathname}</span>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <span className="hidden sm:inline-block px-2.5 py-1 rounded-full bg-slate-900 border border-slate-700 text-slate-300 font-mono">
              Subject: {subjectCode}
            </span>
            <span className="px-2.5 py-1 rounded-full bg-cyan-950/60 border border-cyan-500/30 text-cyan-300 font-medium">
              Research Prototype
            </span>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
};
