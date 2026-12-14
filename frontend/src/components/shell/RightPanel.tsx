import { Box, Button, Chip, IconButton, Stack, Tab, Tabs, Typography } from "@mui/material";
import CloseRoundedIcon from "@mui/icons-material/CloseRounded";
import ShuffleRoundedIcon from "@mui/icons-material/ShuffleRounded";
import ArrowOutwardRoundedIcon from "@mui/icons-material/ArrowOutwardRounded";
import { useMemo, useState } from "react";
import type { ApiTraceStep, HealthStatus, SystemInfo } from "../../types/chat";

const ACCENTS = ["#ff8a2a", "#8b5cf6", "#0ea5e9", "#10b981", "#ec4899", "#eab308"];
const TOPICS = [
  "Employee policies",
  "Customer support",
  "Product specs",
  "Error codes",
  "Team & clients",
  "Integrations",
];

const RightPanel = ({
  prompts,
  onPick,
  onClose,
  trace,
  onRefresh,
  health,
  info,
  modelName,
}: {
  prompts: string[];
  onPick: (text: string) => void;
  onClose: () => void;
  trace: ApiTraceStep[];
  onRefresh: () => void;
  health: HealthStatus | null;
  info: SystemInfo | null;
  modelName?: string;
}) => {
  const [tab, setTab] = useState<"suggestions" | "run">("suggestions");
  const [offset, setOffset] = useState(0);
  const shown = useMemo(() => Array.from({ length: Math.min(6, prompts.length) }, (_, i) => prompts[(i + offset) % prompts.length]), [prompts, offset]);
  return (
    <Box
      component="aside"
      aria-label="Side panel"
      sx={{ width: 300, flexShrink: 0, borderLeft: "1px solid var(--border)", display: "flex", flexDirection: "column", minHeight: 0, bgcolor: "var(--panel)" }}
    >
      <Stack direction="row" alignItems="center" sx={{ px: 1, borderBottom: "1px solid var(--border)" }}>
        <Tabs value={tab} onChange={(_, v) => setTab(v)} sx={{ flexGrow: 1, minHeight: 44, "& .MuiTab-root": { minHeight: 44, textTransform: "none", fontWeight: 600, minWidth: 0 } }}>
          <Tab value="suggestions" label="Suggestions" />
          <Tab value="run" label="Run" />
        </Tabs>
        <IconButton size="small" aria-label="Close side panel" onClick={onClose}>
          <CloseRoundedIcon fontSize="small" />
        </IconButton>
      </Stack>
      <Box sx={{ p: 2, overflowY: "auto", minHeight: 0 }}>
        {tab === "suggestions" ? (
          <>
            <Typography className="display-font" sx={{ fontWeight: 700, fontSize: 18 }}>
              Start with a question.
            </Typography>
            <Typography sx={{ fontSize: 14, color: "var(--muted)", mb: 2 }}>Pick one and ApexFlow answers from your documents and live data.</Typography>
            <Stack spacing={1.25}>
              {shown.map((text, i) => (
                <Box
                  key={text}
                  role="button"
                  tabIndex={0}
                  onClick={() => onPick(text)}
                  onKeyDown={(e) => e.key === "Enter" && onPick(text)}
                  sx={{ display: "flex", gap: 1.5, alignItems: "center", cursor: "pointer", p: 1, borderRadius: "12px", "&:hover": { bgcolor: "var(--panel-2)" } }}
                >
                  <Box sx={{ width: 34, height: 34, borderRadius: "10px", flexShrink: 0, bgcolor: ACCENTS[(i + offset) % ACCENTS.length], display: "grid", placeItems: "center", color: "#fff" }}>
                    <ArrowOutwardRoundedIcon sx={{ fontSize: 18 }} />
                  </Box>
                  <Typography sx={{ fontSize: 14, lineHeight: 1.35 }}>{text}</Typography>
                </Box>
              ))}
            </Stack>
            <Button size="small" startIcon={<ShuffleRoundedIcon />} onClick={() => setOffset((o) => o + 1)} sx={{ mt: 1.5, color: "var(--muted)" }}>
              Shuffle
            </Button>
            <Typography sx={{ fontWeight: 700, mt: 2.5, mb: 1 }}>Topics</Typography>
            <Stack direction="row" spacing={0.75} useFlexGap flexWrap="wrap">
              {TOPICS.map((t) => (
                <Chip key={t} label={t} size="small" variant="outlined" onClick={() => onPick(`Tell me about ${t.toLowerCase()}.`)} />
              ))}
            </Stack>
          </>
        ) : (
          <>
            <Typography sx={{ fontWeight: 700, mb: 1 }}>Latest tool calls</Typography>
            {trace.length === 0 ? (
              <Typography sx={{ fontSize: 14, color: "var(--muted)", mb: 2 }}>No tool was called for the last answer.</Typography>
            ) : (
              <Stack spacing={0.75} sx={{ mb: 2 }}>
                {trace.map((s, i) => (
                  <Box key={i} sx={{ p: 1, borderRadius: "10px", bgcolor: "var(--panel-2)", fontSize: 13 }}>
                    <b>{s.tool ?? "tool"}</b> · {s.status ?? "?"}
                    {s.duration_ms != null ? ` · ${Math.round(s.duration_ms)} ms` : ""}
                  </Box>
                ))}
              </Stack>
            )}
            <Stack direction="row" alignItems="center" justifyContent="space-between" sx={{ mb: 1 }}>
              <Typography sx={{ fontWeight: 700 }}>Runtime</Typography>
              <Button size="small" onClick={onRefresh} sx={{ color: "var(--muted)" }}>
                Refresh
              </Button>
            </Stack>
            {[
              ["Engine", health?.rag_engine_ready ? "Ready" : "Warming"],
              ["Live data (MongoDB)", health?.backend_api_available ? "Reachable" : "Unavailable"],
              ["Model", modelName || info?.llm_model || "..."],
              ["Embedder", info?.embedding_model ?? "..."],
              ["Reranker", info?.rerank_model ?? "..."],
              ["API version", info?.api_version ?? "..."],
              ["Active sessions", String(health?.active_sessions ?? 0)],
            ].map(([k, v]) => (
              <Stack key={k} direction="row" justifyContent="space-between" sx={{ py: 0.5, fontSize: 13, borderBottom: "1px solid var(--border)" }}>
                <span style={{ color: "var(--muted)" }}>{k}</span>
                <span style={{ textAlign: "right", maxWidth: 160, overflowWrap: "anywhere" }}>{v}</span>
              </Stack>
            ))}
          </>
        )}
      </Box>
    </Box>
  );
};

export default RightPanel;
