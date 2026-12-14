import {
  Box,
  Button,
  Chip,
  FormControl,
  IconButton,
  InputAdornment,
  MenuItem,
  Select,
  Stack,
  Switch,
  TextField,
  Typography,
} from "@mui/material";
import SearchRoundedIcon from "@mui/icons-material/SearchRounded";
import AddRoundedIcon from "@mui/icons-material/AddRounded";
import DeleteOutlineRoundedIcon from "@mui/icons-material/DeleteOutlineRounded";
import StorageRoundedIcon from "@mui/icons-material/StorageRounded";
import { useMemo, useState, type ReactNode } from "react";
import type { ModelInfo, SessionSummary, Strategy } from "../../types/chat";
import type { RailTab } from "./RailNav";

const Section = ({ title, children }: { title: string; children: ReactNode }) => (
  <Box sx={{ mb: 2.5 }}>
    <Typography sx={{ fontSize: 12, fontWeight: 700, letterSpacing: 0.6, textTransform: "uppercase", color: "var(--muted)", mb: 1 }}>
      {title}
    </Typography>
    {children}
  </Box>
);

export interface LeftPanelProps {
  tab: RailTab;
  sessions: SessionSummary[];
  titles: Record<string, string>;
  sessionId: string;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
  onNew: () => void;
  models: ModelInfo[];
  modelId: string;
  onModel: (id: string) => void;
  privateMode: boolean;
  onPrivate: (v: boolean) => void;
  strategies: Strategy[];
  strategy: string;
  onStrategy: (id: string) => void;
  pacerOn: boolean;
  onPacer: (v: boolean) => void;
  useWebsocket: boolean;
  onTransport: (v: boolean) => void;
  tools: string[];
  voice: ReactNode;
  disabled: boolean;
}

const sameDay = (a: Date, b: Date) => a.toDateString() === b.toDateString();

const LeftPanel = (p: LeftPanelProps) => {
  const [q, setQ] = useState("");
  const now = new Date();
  const label = (s: SessionSummary) => p.titles[s.session_id] || `Chat ${s.session_id.slice(0, 6)}`;
  const shown = useMemo(
    () => p.sessions.filter((s) => label(s).toLowerCase().includes(q.trim().toLowerCase())),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [p.sessions, p.titles, q],
  );
  const today = p.sessions.filter((s) => sameDay(new Date(s.created_at), now)).length;

  let body: ReactNode;
  if (p.tab === "chats") {
    body = (
      <>
        <TextField
          size="small"
          fullWidth
          placeholder="Search chats"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          slotProps={{
            input: {
              startAdornment: (
                <InputAdornment position="start">
                  <SearchRoundedIcon fontSize="small" />
                </InputAdornment>
              ),
            },
          }}
          sx={{ mb: 1.5, "& .MuiOutlinedInput-root": { borderRadius: "12px", bgcolor: "var(--panel)" } }}
        />
        <Typography sx={{ fontSize: 13, color: "var(--muted)", mb: 1 }}>
          {p.sessions.length} Chats &nbsp; {today} Today &nbsp; {p.sessions.length - today} Other
        </Typography>
        <Box sx={{ flexGrow: 1, overflowY: "auto", minHeight: 0 }}>
          {shown.length === 0 && (
            <Typography sx={{ fontSize: 14, color: "var(--muted)", mt: 1 }}>No chats yet - start a conversation.</Typography>
          )}
          {shown.map((s) => {
            const active = s.session_id === p.sessionId;
            return (
              <Box
                key={s.session_id}
                role="button"
                tabIndex={0}
                onClick={() => p.onOpen(s.session_id)}
                onKeyDown={(e) => e.key === "Enter" && p.onOpen(s.session_id)}
                sx={{
                  display: "flex",
                  alignItems: "center",
                  gap: 0.5,
                  px: 1.25,
                  py: 1,
                  mb: 0.5,
                  borderRadius: "12px",
                  cursor: "pointer",
                  bgcolor: active ? "var(--accent-soft)" : "transparent",
                  "&:hover": { bgcolor: active ? "var(--accent-soft)" : "var(--panel-2)" },
                  "&:hover .del": { opacity: 1 },
                }}
              >
                <Box sx={{ minWidth: 0, flexGrow: 1 }}>
                  <Typography noWrap sx={{ fontSize: 14, fontWeight: active ? 600 : 500 }}>
                    {label(s)}
                  </Typography>
                  <Typography sx={{ fontSize: 12, color: "var(--muted)" }}>
                    {s.message_count} messages · {new Date(s.created_at).toLocaleDateString()}
                  </Typography>
                </Box>
                <IconButton
                  className="del"
                  size="small"
                  aria-label="Delete chat"
                  onClick={(e) => {
                    e.stopPropagation();
                    p.onDelete(s.session_id);
                  }}
                  sx={{ opacity: 0, color: "var(--muted)" }}
                >
                  <DeleteOutlineRoundedIcon fontSize="small" />
                </IconButton>
              </Box>
            );
          })}
        </Box>
      </>
    );
  } else if (p.tab === "models") {
    body = (
      <Box sx={{ overflowY: "auto", minHeight: 0 }}>
        <Section title="Model">
          <FormControl fullWidth size="small">
            <Select
              value={p.models.some((m) => m.id === p.modelId) ? p.modelId : ""}
              onChange={(e) => p.onModel(e.target.value)}
              disabled={p.disabled || p.models.length === 0}
              displayEmpty
              sx={{ borderRadius: "12px", bgcolor: "var(--panel)" }}
            >
              {p.models.map((m) => (
                <MenuItem key={m.id} value={m.id}>
                  {m.display_name}
                  <Chip size="small" label={m.badge} color={m.local ? "success" : "default"} sx={{ ml: 1 }} />
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Section>
        <Section title="Retrieval strategy">
          <FormControl fullWidth size="small">
            <Select
              value={p.strategies.some((s) => s.id === p.strategy) ? p.strategy : ""}
              onChange={(e) => p.onStrategy(e.target.value)}
              disabled={p.disabled}
              displayEmpty
              sx={{ borderRadius: "12px", bgcolor: "var(--panel)" }}
            >
              {p.strategies.map((s) => (
                <MenuItem key={s.id} value={s.id}>
                  {s.name}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
          <Typography sx={{ fontSize: 13, color: "var(--muted)", mt: 1 }}>
            {p.strategies.find((s) => s.id === p.strategy)?.description}
          </Typography>
        </Section>
        <Section title="Options">
          {[
            ["Private mode (local models only)", p.privateMode, p.onPrivate],
            ["Smooth streaming (frame pacer)", p.pacerOn, p.onPacer],
            ["WebSocket transport (off = REST/SSE)", p.useWebsocket, p.onTransport],
          ].map(([text, on, set]) => (
            <Stack key={text as string} direction="row" alignItems="center" justifyContent="space-between" sx={{ py: 0.25 }}>
              <Typography sx={{ fontSize: 14 }}>{text as string}</Typography>
              <Switch size="small" checked={on as boolean} onChange={(e) => (set as (v: boolean) => void)(e.target.checked)} />
            </Stack>
          ))}
        </Section>
      </Box>
    );
  } else if (p.tab === "tools") {
    body = (
      <Box sx={{ overflowY: "auto", minHeight: 0 }}>
        <Section title={`Live-data tools (${p.tools.length})`}>
          <Typography sx={{ fontSize: 13, color: "var(--muted)", mb: 1 }}>
            The assistant can call these against MongoDB while it answers.
          </Typography>
          <Stack direction="row" spacing={0.75} useFlexGap flexWrap="wrap">
            {p.tools.length === 0 && <Typography sx={{ fontSize: 14, color: "var(--muted)" }}>No tools available.</Typography>}
            {p.tools.map((t) => (
              <Chip key={t} size="small" icon={<StorageRoundedIcon />} label={t} variant="outlined" />
            ))}
          </Stack>
        </Section>
      </Box>
    );
  } else {
    body = <Box sx={{ overflowY: "auto", overflowX: "hidden", minHeight: 0 }}>{p.voice}</Box>;
  }

  return (
    <Box sx={{ width: 300, flexShrink: 0, display: "flex", flexDirection: "column", minHeight: 0, pr: 1.5, pb: 1.5 }}>
      {body}
      {p.tab === "chats" && (
        <Button
          fullWidth
          variant="outlined"
          startIcon={<AddRoundedIcon />}
          onClick={p.onNew}
          sx={{ mt: 1.5, borderRadius: "12px", color: "var(--text)", borderColor: "var(--border)", bgcolor: "var(--panel)" }}
        >
          New chat
        </Button>
      )}
    </Box>
  );
};

export default LeftPanel;
