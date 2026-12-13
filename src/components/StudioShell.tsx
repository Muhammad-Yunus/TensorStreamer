import React, { useEffect, useState } from 'react';
import {
  Activity,
  BarChart2,
  Bell,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Download,
  Folder,
  Loader2,
  LogOut,
  Play,
  Plus,
  RefreshCw,
  Search,
  Settings,
  Square,
  Upload,
  Workflow,
  Wrench,
  X,
} from 'lucide-react';
import type {
  NavRoute,
  NsightProfileProgress,
  SystemLogEntry,
  SystemStatusInfo,
  UserProfile,
  WorkerInfo,
  WorkspaceItem,
} from '../types/studio';

interface StudioShellProps {
  activeRoute: NavRoute;
  onNavigate: (route: NavRoute, workspaceId?: string) => void;
  workspaces: WorkspaceItem[];
  activeWorkspace: WorkspaceItem | null;
  onSelectWorkspace: (ws: WorkspaceItem) => void;
  currentUser: UserProfile;
  onLogout: () => void;
  worker: WorkerInfo | null;
  systemStatus: SystemStatusInfo | null;
  liveProfiling: boolean;
  isPipelineRunning: boolean;
  profilingNsight?: boolean;
  nsightProgress?: NsightProfileProgress | null;
  onNewWorkspace: () => void;
  onRunPipeline: () => void;
  onProfileNsight: () => void;
  onBuildEngine: () => void;
  onExportOnnx: () => void;
  onToggleLiveProfiling: () => void;
  onExportNsys: () => void;
  onRestartWorker: () => void;
  logs: SystemLogEntry[];
  children: React.ReactNode;
}

function getInitials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return 'U';
  if (parts.length === 1) return parts[0]!.slice(0, 2).toUpperCase();
  return (parts[0]![0]! + parts[parts.length - 1]![0]!).toUpperCase();
}

export const StudioShell: React.FC<StudioShellProps> = ({
  activeRoute,
  onNavigate,
  workspaces,
  activeWorkspace,
  onSelectWorkspace,
  currentUser,
  onLogout,
  worker,
  systemStatus,
  liveProfiling,
  isPipelineRunning,
  profilingNsight = false,
  nsightProgress = null,
  onNewWorkspace,
  onRunPipeline,
  onProfileNsight,
  onBuildEngine,
  onExportOnnx,
  onToggleLiveProfiling,
  onExportNsys,
  onRestartWorker,
  logs,
  children,
}) => {
  const [railExpanded, setRailExpanded] = useState(false);
  const [wsDropdownOpen, setWsDropdownOpen] = useState(false);
  const [cmdOpen, setCmdOpen] = useState(false);
  const [cmdQuery, setCmdQuery] = useState('');
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [profileElapsedSec, setProfileElapsedSec] = useState(0);

  useEffect(() => {
    if (!profilingNsight) {
      setProfileElapsedSec(0);
      return;
    }
    const startedAt = Date.now();
    const timer = setInterval(() => {
      setProfileElapsedSec((Date.now() - startedAt) / 1000);
    }, 250);
    return () => clearInterval(timer);
  }, [profilingNsight]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCmdOpen((v) => !v);
      } else if (e.key === 'Escape') {
        setCmdOpen(false);
        setWsDropdownOpen(false);
        setNotifOpen(false);
        setProfileMenuOpen(false);
        setSettingsOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const searchPlaceholder =
    activeRoute === 'models'
      ? 'Search models, layers, engines... (Ctrl+K)'
      : activeRoute === 'canvas'
        ? 'Search nodes, CUDA kernels, pipelines... (Ctrl+K)'
        : 'Search workspaces, pipelines, CUDA kernels... (Ctrl+K)';

  const navItems: Array<{ id: NavRoute; label: string; icon: React.ReactNode }> = [
    { id: 'workspaces', label: 'Workspaces', icon: <Folder className="w-[18px] h-[18px]" /> },
    { id: 'canvas', label: 'Node Editor', icon: <Workflow className="w-[18px] h-[18px]" /> },
    { id: 'models', label: 'Model Inspector', icon: <Cpu className="w-[18px] h-[18px]" /> },
    { id: 'telemetry', label: 'Resource Monitor', icon: <Activity className="w-[18px] h-[18px]" /> },
  ];

  const filteredCmdWorkspaces = workspaces.filter(
    (w) =>
      w.title.toLowerCase().includes(cmdQuery.toLowerCase()) ||
      w.slug.toLowerCase().includes(cmdQuery.toLowerCase()) ||
      w.tags.some((t) => t.toLowerCase().includes(cmdQuery.toLowerCase())),
  );

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#F3F4F6] text-[#0F1115]">
      {/* Fixed Top Header (52px) */}
      <header className="h-[52px] shrink-0 bg-[#FFFFFF] border-b border-[#E2E8F0] px-3 flex items-center justify-between gap-3 z-30">
        {/* Left: Logo + Brand + Workspace Dropdown */}
        <div className="flex items-center gap-3 min-w-0 shrink-0">
          <button
            type="button"
            onClick={() => onNavigate('workspaces')}
            className="flex items-center gap-2.5 text-left focus:outline-none"
          >
            <div className="w-7 h-7 rounded-md bg-[#EBF5FF] border border-[#0078D4]/30 flex items-center justify-center shrink-0">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <polygon
                  points="12,2 21,7 21,17 12,22 3,17 3,7"
                  stroke="#0078D4"
                  strokeWidth="2"
                  fill="#0078D4"
                  fillOpacity="0.16"
                />
                <circle cx="12" cy="12" r="3" fill="#0078D4" />
              </svg>
            </div>
            <div className="leading-none">
              <div className="text-[14px] font-semibold tracking-tight text-[#0F1115] whitespace-nowrap">
                TensorStreamer
              </div>
              <div className="text-[10px] text-[#5C6A79] mt-0.5 whitespace-nowrap">Studio IDE</div>
            </div>
          </button>

          <div className="h-6 w-px bg-[#E2E8F0]" />

          {/* Active Workspace Dropdown */}
          <div className="relative flex items-center gap-2">
            <button
              type="button"
              onClick={() => setWsDropdownOpen((o) => !o)}
              className="h-8 px-2.5 bg-[#F8FAFC] hover:bg-[#EDF2F7] border border-[#CBD5E1] rounded-md flex items-center gap-2 text-[12px] font-medium text-[#0F1115] transition-colors whitespace-nowrap"
            >
              <span className="truncate max-w-[165px]">
                {activeWorkspace ? activeWorkspace.slug : 'No Workspace'}
              </span>
              <ChevronDown className="w-3.5 h-3.5 text-[#5C6A79]" />
            </button>
            {activeWorkspace && (
              <span
                title={`Workspace status: ${activeWorkspace.status}`}
                className={`text-[10.5px] font-medium px-1.5 py-0.5 rounded whitespace-nowrap ${
                  activeWorkspace.status === 'Active'
                    ? 'bg-[#E6F4EA] text-[#107C41]'
                    : activeWorkspace.status === 'Error'
                      ? 'bg-[#FDE7E9] text-[#A80000]'
                      : 'bg-[#EDF2F7] text-[#5C6A79]'
                }`}
              >
                {activeWorkspace.status}
              </span>
            )}

            {wsDropdownOpen && (
              <div className="absolute left-0 top-10 w-72 bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg py-1.5 z-50">
                <div className="px-3 py-1 text-[11px] font-medium text-[#5C6A79] border-b border-[#E2E8F0]">
                  Switch Active Workspace ({workspaces.length})
                </div>
                <div className="max-h-64 overflow-y-auto py-1">
                  {workspaces.length === 0 ? (
                    <div className="px-3 py-3 text-[12px] text-[#5C6A79]">
                      No workspaces created yet.
                    </div>
                  ) : (
                    workspaces.map((ws) => (
                      <button
                        key={ws.id}
                        type="button"
                        onClick={() => {
                          onSelectWorkspace(ws);
                          setWsDropdownOpen(false);
                        }}
                        className={`w-full px-3 py-2 text-left flex items-center justify-between text-[12px] hover:bg-[#EDF2F7] transition-colors ${
                          ws.id === activeWorkspace?.id
                            ? 'text-[#0078D4] bg-[#EBF5FF] font-medium'
                            : 'text-[#0F1115]'
                        }`}
                      >
                        <span className="truncate font-mono">{ws.slug}</span>
                        <span
                          className={`text-[10px] font-medium ${
                            ws.status === 'Active' ? 'text-[#107C41]' : 'text-[#5C6A79]'
                          }`}
                        >
                          {ws.status}
                        </span>
                      </button>
                    ))
                  )}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Center: Global Command Search */}
        <button
          type="button"
          onClick={() => setCmdOpen(true)}
          className="hidden md:flex items-center gap-2 flex-1 max-w-[380px] h-8 px-3 bg-[#EDF2F7] hover:bg-[#E2E8F0]/70 border border-[#CBD5E1] rounded-md text-[12px] text-[#8B949E] transition-colors text-left"
        >
          <Search className="w-3.5 h-3.5 text-[#5C6A79] shrink-0" />
          <span className="truncate">{searchPlaceholder}</span>
        </button>

        {/* Right: Contextual Primary Action + Bell + User Profile */}
        <div className="flex items-center gap-2.5 shrink-0">
          {activeRoute === 'workspaces' && (
            <button
              type="button"
              onClick={onNewWorkspace}
              className="h-8 px-3.5 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[12px] font-medium rounded-md flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>New Workspace</span>
            </button>
          )}

          {activeRoute === 'canvas' && (
            <>
              <button
                type="button"
                onClick={onRunPipeline}
                disabled={!activeWorkspace}
                className={`h-8 px-3.5 disabled:opacity-50 text-white text-[12px] font-medium rounded-md flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 ${
                  isPipelineRunning
                    ? 'bg-[#A80000] hover:bg-[#8B0000]'
                    : 'bg-[#0078D4] hover:bg-[#106EBE]'
                }`}
              >
                {isPipelineRunning ? (
                  <>
                    <Square className="w-3.5 h-3.5 fill-current" />
                    <span>Stop Pipeline</span>
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5 fill-current" />
                    <span>Run Pipeline</span>
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={onProfileNsight}
                disabled={!activeWorkspace || profilingNsight}
                className={`h-8 px-3 disabled:opacity-70 border text-[12px] font-medium rounded-md flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 ${
                  profilingNsight
                    ? 'bg-[#EBF5FF] border-[#0078D4] text-[#0078D4]'
                    : 'bg-[#FFFFFF] hover:bg-[#EDF2F7] border-[#CBD5E1] text-[#0F1115]'
                }`}
              >
                {profilingNsight ? (
                  <>
                    <Loader2 className="w-3.5 h-3.5 text-[#0078D4] animate-spin" />
                    <span className="tabular-nums">
                      Profiling... {nsightProgress?.progress ?? 10}%
                    </span>
                  </>
                ) : (
                  <>
                    <BarChart2 className="w-3.5 h-3.5 text-[#5C6A79]" />
                    <span>Profile (Nsight)</span>
                  </>
                )}
              </button>
            </>
          )}

          {activeRoute === 'models' && (
            <>
              <button
                type="button"
                onClick={onBuildEngine}
                className="h-8 px-3.5 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[12px] font-medium rounded-md flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0"
              >
                <Wrench className="w-3.5 h-3.5" />
                <span>Build .engine</span>
              </button>
              <button
                type="button"
                onClick={onExportOnnx}
                className="h-8 px-3 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] text-[12px] font-medium rounded-md flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0"
              >
                <Upload className="w-3.5 h-3.5 text-[#5C6A79]" />
                <span>Export Model</span>
              </button>
            </>
          )}

          {activeRoute === 'telemetry' && (
            <>
              <button
                type="button"
                onClick={onToggleLiveProfiling}
                className={`h-8 px-3.5 text-[12px] font-medium rounded-md flex items-center gap-2 transition-colors whitespace-nowrap shrink-0 ${
                  liveProfiling
                    ? 'bg-[#0078D4] hover:bg-[#106EBE] text-white'
                    : 'bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115]'
                }`}
              >
                <span>{liveProfiling ? 'Live Telemetry' : 'Telemetry Paused'}</span>
              </button>
              <button
                type="button"
                onClick={onExportNsys}
                className="h-8 px-3 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] text-[12px] font-medium rounded-md flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0"
              >
                <Download className="w-3.5 h-3.5 text-[#5C6A79]" />
                <span>Export .nsys</span>
              </button>
            </>
          )}

          {/* Notification Bell */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setNotifOpen((o) => !o)}
              aria-label="Worker Event Log Popover"
              className="w-8 h-8 rounded-md hover:bg-[#EDF2F7] flex items-center justify-center text-[#5C6A79] hover:text-[#0F1115] transition-colors relative"
            >
              <Bell className="w-4 h-4" />
              {logs.some((l) => l.level === 'WARN' || l.level === 'ERROR') && (
                <span className="absolute top-1.5 right-1.5 w-1.5 h-1.5 rounded-full bg-[#D83B01]" />
              )}
            </button>

            {notifOpen && (
              <div className="absolute right-0 top-10 w-80 bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-3 z-50">
                <div className="flex items-center justify-between pb-2 mb-2 border-b border-[#E2E8F0]">
                  <span className="text-[12px] font-semibold text-[#0F1115]">Recent System Events</span>
                  <button
                    type="button"
                    onClick={() => setNotifOpen(false)}
                    className="text-[#5C6A79] hover:text-[#0F1115]"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
                <div className="space-y-2 max-h-60 overflow-y-auto">
                  {logs.length === 0 ? (
                    <div className="text-[11px] text-[#5C6A79]">No events recorded yet.</div>
                  ) : (
                    logs.slice(0, 8).map((item) => (
                      <div key={item.id} className="text-[11px] border-b border-[#E2E8F0] pb-1.5 last:border-0">
                        <div className="flex items-center justify-between font-mono text-[10px] text-[#8B949E]">
                          <span>[{item.source}]</span>
                          <span>{item.timestampStr}</span>
                        </div>
                        <div className="text-[#0F1115] mt-0.5 line-clamp-2">{item.message}</div>
                      </div>
                    ))
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Authenticated User Profile */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setProfileMenuOpen((o) => !o)}
              className="h-8 pl-1.5 pr-2.5 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] rounded-md flex items-center gap-2 text-[12px] text-[#0F1115] whitespace-nowrap transition-colors"
            >
              <span className="w-5 h-5 rounded-full bg-[#0078D4] text-white text-[10px] font-semibold flex items-center justify-center shrink-0">
                {getInitials(currentUser.name)}
              </span>
              <span className="max-w-[130px] truncate font-medium">{currentUser.name}</span>
              <ChevronDown className="w-3.5 h-3.5 text-[#5C6A79]" />
            </button>

            {profileMenuOpen && (
              <div className="absolute right-0 top-10 w-60 bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg py-1.5 z-50">
                <div className="px-3 py-2 border-b border-[#E2E8F0]">
                  <div className="text-[12.5px] font-semibold text-[#0F1115] truncate">
                    {currentUser.name}
                  </div>
                  <div className="text-[11px] font-mono text-[#5C6A79] truncate mt-0.5">
                    {currentUser.email}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setProfileMenuOpen(false);
                    setSettingsOpen(true);
                  }}
                  className="w-full px-3 py-2 text-left text-[12px] text-[#0F1115] hover:bg-[#EDF2F7] flex items-center gap-2"
                >
                  <Settings className="w-3.5 h-3.5 text-[#5C6A79]" />
                  <span>Host &amp; Account Settings</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setProfileMenuOpen(false);
                    onLogout();
                  }}
                  className="w-full px-3 py-2 text-left text-[12px] text-[#A80000] hover:bg-[#FDE7E9] flex items-center gap-2"
                >
                  <LogOut className="w-3.5 h-3.5" />
                  <span>Sign Out</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Live Nsight Systems Profiling Progress Strip */}
      {profilingNsight && (
        <div className="shrink-0 bg-[#FFFFFF] border-b border-[#CBD5E1] px-4 py-2 z-20">
          <div className="flex items-center justify-between gap-4 text-[11.5px]">
            <div className="flex items-center gap-2 min-w-0">
              <Loader2 className="w-3.5 h-3.5 text-[#0078D4] animate-spin shrink-0" />
              <span className="font-semibold text-[#0F1115] whitespace-nowrap">
                Nsight Systems Capture
              </span>
              <span className="text-[#8B949E]" aria-hidden="true">
                ·
              </span>
              <span className="font-mono text-[#5C6A79] truncate">
                {nsightProgress?.message || 'Capturing CUDA kernels & NVTX ranges via nsys...'}
              </span>
            </div>
            <div className="flex items-center gap-3 font-mono tabular-nums text-[11px] shrink-0">
              <span className="text-[#5C6A79]">{profileElapsedSec.toFixed(1)}s</span>
              <span className="font-semibold text-[#0078D4]">
                {nsightProgress?.progress ?? 10}%
              </span>
            </div>
          </div>
          <div className="mt-1.5 h-1.5 w-full bg-[#EDF2F7] rounded-full overflow-hidden">
            <div
              className="h-full bg-[#0078D4] transition-all duration-300"
              style={{ width: `${Math.max(8, Math.min(100, nsightProgress?.progress ?? 10))}%` }}
            />
          </div>
        </div>
      )}

      {/* Main Body */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        <aside
          className={`${
            railExpanded ? 'w-[176px]' : 'w-[48px]'
          } shrink-0 bg-[#FFFFFF] border-r border-[#E2E8F0] flex flex-col justify-between py-3 transition-all duration-150 select-none z-20`}
        >
          <nav className="flex flex-col gap-2 px-1.5" aria-label="Primary Workspace Navigation">
            {navItems.map((item) => {
              const isActive = activeRoute === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onNavigate(item.id)}
                  title={item.label}
                  className={`h-9 flex items-center rounded-lg transition-colors ${
                    railExpanded ? 'px-2.5 gap-2.5 justify-start' : 'w-9 mx-auto justify-center'
                  } ${
                    isActive
                      ? 'bg-[#0078D4] text-white'
                      : 'text-[#5C6A79] hover:text-[#0F1115] hover:bg-[#EDF2F7]'
                  }`}
                >
                  <span className="shrink-0">{item.icon}</span>
                  {railExpanded && (
                    <span className="text-[12px] font-medium whitespace-nowrap truncate">
                      {item.label}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          <div className="flex flex-col gap-2 px-1.5">
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              title="Host & Account Settings"
              className={`h-9 flex items-center rounded-lg text-[#5C6A79] hover:text-[#0F1115] hover:bg-[#EDF2F7] transition-colors ${
                railExpanded ? 'px-2.5 gap-2.5 justify-start' : 'w-9 mx-auto justify-center'
              }`}
            >
              <Settings className="w-[18px] h-[18px] shrink-0" />
              {railExpanded && <span className="text-[12px] font-medium">Settings</span>}
            </button>

            <button
              type="button"
              onClick={() => setRailExpanded((e) => !e)}
              title={railExpanded ? 'Collapse Sidebar' : 'Expand Sidebar'}
              className={`h-8 flex items-center rounded-lg text-[#5C6A79] hover:text-[#0F1115] hover:bg-[#EDF2F7] transition-colors ${
                railExpanded ? 'px-2.5 gap-2.5 justify-start' : 'w-9 mx-auto justify-center'
              }`}
            >
              {railExpanded ? (
                <>
                  <ChevronLeft className="w-4 h-4 shrink-0" />
                  <span className="text-[11px]">Collapse</span>
                </>
              ) : (
                <ChevronLeft className="w-4 h-4 shrink-0" />
              )}
            </button>
          </div>
        </aside>

        <main className="flex-1 min-w-0 min-h-0 overflow-hidden bg-[#F3F4F6]">{children}</main>
      </div>

      {/* Global Command Search Modal (Ctrl+K) */}
      {cmdOpen && (
        <div
          className="fixed inset-0 bg-[#0F1115]/35 z-50 flex items-start justify-center pt-24 px-4"
          onClick={() => setCmdOpen(false)}
        >
          <div
            className="w-full max-w-lg bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-2.5 px-3.5 py-2.5 border-b border-[#E2E8F0]">
              <Search className="w-4 h-4 text-[#5C6A79]" />
              <input
                type="text"
                autoFocus
                value={cmdQuery}
                onChange={(e) => setCmdQuery(e.target.value)}
                placeholder="Jump to view or workspace..."
                className="flex-1 bg-transparent text-[13px] text-[#0F1115] placeholder-[#8B949E] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setCmdOpen(false)}
                className="text-[11px] font-mono text-[#5C6A79] px-1.5 py-0.5 bg-[#EDF2F7] border border-[#CBD5E1] rounded"
              >
                ESC
              </button>
            </div>
            <div className="max-h-72 overflow-y-auto p-2 space-y-1">
              <div className="px-2 py-1 text-[10px] font-semibold text-[#5C6A79] uppercase tracking-wider">
                Views
              </div>
              {navItems.map((nav) => (
                <button
                  key={nav.id}
                  type="button"
                  onClick={() => {
                    onNavigate(nav.id);
                    setCmdOpen(false);
                  }}
                  className="w-full px-2.5 py-1.5 rounded-md hover:bg-[#EDF2F7] flex items-center justify-between text-[12px] text-[#0F1115]"
                >
                  <span className="flex items-center gap-2">
                    <span className="text-[#5C6A79]">{nav.icon}</span>
                    {nav.label}
                  </span>
                  <ChevronRight className="w-3.5 h-3.5 text-[#8B949E]" />
                </button>
              ))}
              <div className="px-2 pt-2 pb-1 text-[10px] font-semibold text-[#5C6A79] uppercase tracking-wider">
                Workspaces ({filteredCmdWorkspaces.length})
              </div>
              {filteredCmdWorkspaces.slice(0, 6).map((ws) => (
                <button
                  key={ws.id}
                  type="button"
                  onClick={() => {
                    onSelectWorkspace(ws);
                    onNavigate('canvas', ws.id);
                    setCmdOpen(false);
                  }}
                  className="w-full px-2.5 py-1.5 rounded-md hover:bg-[#EDF2F7] flex items-center justify-between text-[12px]"
                >
                  <div className="text-left">
                    <div className="text-[#0F1115] font-medium">{ws.title}</div>
                    <div className="text-[11px] font-mono text-[#5C6A79]">{ws.slug}</div>
                  </div>
                  <span className="text-[11px] font-mono tabular-nums text-[#5C6A79]">
                    {ws.fps !== null ? `${ws.fps} FPS` : ws.status}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Host & Account Settings Modal */}
      {settingsOpen && (
        <div
          className="fixed inset-0 bg-[#0F1115]/35 z-50 flex items-center justify-center px-4"
          onClick={() => setSettingsOpen(false)}
        >
          <div
            className="w-full max-w-lg bg-[#FFFFFF] border border-[#CBD5E1] rounded-lg p-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between pb-3 mb-4 border-b border-[#E2E8F0]">
              <div>
                <h2 className="text-[15px] font-semibold text-[#0F1115]">
                  Host Runtime &amp; Account Settings
                </h2>
                <p className="text-[12px] text-[#5C6A79] mt-0.5">
                  Node-level CUDA, TensorRT, and DeepStream settings are configured inside each
                  node&apos;s Properties panel on the Canvas.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSettingsOpen(false)}
                className="text-[#5C6A79] hover:text-[#0F1115]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-3 text-[12px]">
              <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-md p-3 flex items-center justify-between">
                <div>
                  <div className="text-[#5C6A79] text-[11px]">Signed-In Account</div>
                  <div className="font-medium text-[#0F1115] mt-0.5">
                    {currentUser.name}{' '}
                    <span className="font-mono text-[11px] text-[#5C6A79]">
                      ({currentUser.email})
                    </span>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setSettingsOpen(false);
                    onLogout();
                  }}
                  className="h-7 px-2.5 bg-[#FFFFFF] hover:bg-[#FDE7E9] border border-[#CBD5E1] text-[#A80000] rounded text-[11px] font-medium"
                >
                  Sign Out
                </button>
              </div>

              <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-md p-3">
                <div className="text-[#5C6A79] text-[11px]">PostgreSQL Persistence</div>
                <div
                  className={`font-mono mt-1 ${
                    systemStatus?.databaseConnected ? 'text-[#107C41]' : 'text-[#D83B01]'
                  }`}
                >
                  {systemStatus?.databaseConnected
                    ? 'Connected (schema: tensorstreamer)'
                    : `Memory Fallback — ${systemStatus?.databaseError || 'Not configured'}`}
                </div>
              </div>

              <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-md p-3">
                <div className="text-[#5C6A79] text-[11px]">RustFS Object Storage (S3)</div>
                <div
                  className={`font-mono mt-1 ${
                    systemStatus?.rustfsConnected
                      ? 'text-[#107C41]'
                      : systemStatus?.rustfsConfigured
                        ? 'text-[#D83B01]'
                        : 'text-[#5C6A79]'
                  }`}
                >
                  {systemStatus?.rustfsConnected
                    ? `Connected • bucket "${systemStatus.rustfsBucket}" (${systemStatus.rustfsEndpoint})`
                    : systemStatus?.rustfsConfigured
                      ? `Configured (${systemStatus.rustfsBucket}) — ${systemStatus.rustfsError || 'Offline'}`
                      : 'Local Disk Fallback — Set RUSTFS_ENDPOINT & credentials'}
                </div>
              </div>

              <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-md p-3">
                <div className="flex items-center justify-between mb-2">
                  <div>
                    <div className="text-[#5C6A79] text-[11px]">Internal Python Worker (IPC)</div>
                    <div className="font-mono text-[#0F1115] mt-0.5">
                      PID {worker?.pid ?? '—'} • {worker?.gpuModel || 'Probing...'}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={onRestartWorker}
                    className="h-7 px-2.5 bg-[#FFFFFF] hover:bg-[#EDF2F7] border border-[#CBD5E1] text-[#0F1115] rounded text-[11px] flex items-center gap-1.5"
                  >
                    <RefreshCw className="w-3 h-3" />
                    <span>Restart Worker</span>
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                  {(
                    [
                      ['NVIDIA GPU', worker?.capabilities.hasGpu],
                      ['NVML Telemetry', worker?.capabilities.nvml],
                      ['CUDA / nvcc', worker?.capabilities.cuda],
                      ['NVRTC JIT', worker?.capabilities.nvrtc],
                      ['TensorRT SDK', worker?.capabilities.tensorrt],
                      ['trtexec CLI', worker?.capabilities.trtexec],
                      ['DeepStream', worker?.capabilities.deepstream],
                      ['Nsight nsys', worker?.capabilities.nsight],
                      ['PyTorch (.pt)', worker?.capabilities.torch],
                      ['ONNX SDK', worker?.capabilities.onnx],
                    ] as const
                  ).map(([label, ok]) => (
                    <div
                      key={label}
                      className="bg-[#FFFFFF] border border-[#E2E8F0] rounded px-2.5 py-1.5 flex items-center justify-between"
                    >
                      <span className="text-[#0F1115]">{label}</span>
                      <span className={ok ? 'text-[#107C41]' : 'text-[#A80000]'}>
                        {ok ? 'Detected' : 'Missing'}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="mt-5 flex justify-end">
              <button
                type="button"
                onClick={() => setSettingsOpen(false)}
                className="h-8 px-4 bg-[#0078D4] hover:bg-[#106EBE] text-white text-[12px] font-medium rounded-md"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
