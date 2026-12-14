import { Box, FormControl, IconButton, MenuItem, Select, Tooltip, Typography } from "@mui/material";
import AddRoundedIcon from "@mui/icons-material/AddRounded";
import ArrowUpwardRoundedIcon from "@mui/icons-material/ArrowUpwardRounded";
import StopRoundedIcon from "@mui/icons-material/StopRounded";
import MicNoneRoundedIcon from "@mui/icons-material/MicNoneRounded";
import SpeedRoundedIcon from "@mui/icons-material/SpeedRounded";
import type { ModelInfo, Strategy } from "../../types/chat";

const pill = {
  fontSize: 13,
  fontWeight: 600,
  "& .MuiSelect-select": { py: 0.25, pr: "24px !important", pl: 1 },
  "& fieldset": { border: "none" },
  borderRadius: "10px",
  color: "var(--text)",
  "&:hover": { bgcolor: "var(--panel-2)" },
} as const;

const Composer = ({
  value,
  onChange,
  onSend,
  onStop,
  responding,
  disabled,
  onUpload,
  onVoice,
  voiceOpen,
  models,
  modelId,
  onModel,
  strategies,
  strategy,
  onStrategy,
  statusLeft,
  statusRight,
}: {
  value: string;
  onChange: (v: string) => void;
  onSend: () => void;
  onStop: () => void;
  responding: boolean;
  disabled: boolean;
  onUpload: () => void;
  onVoice: () => void;
  voiceOpen: boolean;
  models: ModelInfo[];
  modelId: string;
  onModel: (id: string) => void;
  strategies: Strategy[];
  strategy: string;
  onStrategy: (id: string) => void;
  statusLeft: string;
  statusRight: string;
}) => (
  <Box sx={{ width: "100%", maxWidth: 760, mx: "auto" }}>
    <Box
      sx={{
        borderRadius: "20px",
        border: "1px solid var(--border)",
        bgcolor: "var(--panel)",
        boxShadow: "var(--shadow)",
        px: 2,
        pt: 1.5,
        pb: 1,
        "&:focus-within": { borderColor: "var(--accent)" },
      }}
    >
      <Box
        component="textarea"
        aria-label="Message"
        rows={2}
        value={value}
        disabled={disabled}
        placeholder="Ask about policies, product specs, support issues or your team..."
        onChange={(e: React.ChangeEvent<HTMLTextAreaElement>) => onChange(e.target.value)}
        onKeyDown={(e: React.KeyboardEvent) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            onSend();
          }
        }}
        sx={{ width: "100%", border: "none", outline: "none", resize: "none", bgcolor: "transparent", color: "var(--text)", font: "inherit", fontSize: 15, lineHeight: 1.5 }}
      />
      <Box sx={{ display: "flex", alignItems: "center", gap: 0.5 }}>
        <Tooltip title="Upload and index a document (.txt .md .pdf .docx)">
          <IconButton size="small" aria-label="Upload document" onClick={onUpload} sx={{ color: "var(--muted)" }}>
            <AddRoundedIcon />
          </IconButton>
        </Tooltip>
        <Tooltip title="Voice call">
          <IconButton size="small" aria-label="Voice call" onClick={onVoice} sx={{ color: voiceOpen ? "var(--accent-ink)" : "var(--muted)" }}>
            <MicNoneRoundedIcon />
          </IconButton>
        </Tooltip>
        <FormControl size="small" sx={{ minWidth: 0 }}>
          <Select
            value={strategies.some((s) => s.id === strategy) ? strategy : ""}
            onChange={(e) => onStrategy(e.target.value)}
            displayEmpty
            disabled={disabled}
            aria-label="Retrieval strategy"
            renderValue={(v) => (
              <Box component="span" sx={{ color: "var(--accent-ink)", display: "inline-flex", alignItems: "center", gap: 0.5 }}>
                <SpeedRoundedIcon sx={{ fontSize: 16 }} />
                {strategies.find((s) => s.id === v)?.name ?? "Strategy"}
              </Box>
            )}
            sx={pill}
          >
            {strategies.map((s) => (
              <MenuItem key={s.id} value={s.id}>
                <Box>
                  <Typography sx={{ fontSize: 14, fontWeight: 600 }}>{s.name}</Typography>
                  <Typography sx={{ fontSize: 12, color: "var(--muted)", whiteSpace: "normal", maxWidth: 320 }}>{s.description}</Typography>
                </Box>
              </MenuItem>
            ))}
          </Select>
        </FormControl>
        <Box sx={{ flexGrow: 1 }} />
        <FormControl size="small">
          <Select
            value={models.some((m) => m.id === modelId) ? modelId : ""}
            onChange={(e) => onModel(e.target.value)}
            displayEmpty
            disabled={disabled || models.length === 0}
            aria-label="Model"
            renderValue={(v) => models.find((m) => m.id === v)?.display_name ?? "Model"}
            sx={pill}
          >
            {models.map((m) => (
              <MenuItem key={m.id} value={m.id}>
                {m.display_name}
                <Typography component="span" sx={{ ml: 1, fontSize: 11, color: m.local ? "success.main" : "var(--muted)" }}>
                  {m.badge}
                </Typography>
              </MenuItem>
            ))}
          </Select>
        </FormControl>
        {responding ? (
          <IconButton aria-label="Stop" onClick={onStop} sx={{ bgcolor: "var(--text)", color: "var(--bg)", "&:hover": { bgcolor: "var(--text)" }, width: 36, height: 36 }}>
            <StopRoundedIcon fontSize="small" />
          </IconButton>
        ) : (
          <IconButton
            aria-label="Send"
            onClick={onSend}
            disabled={!value.trim() || disabled}
            sx={{
              width: 36,
              height: 36,
              bgcolor: "var(--accent)",
              color: "#fff",
              "&:hover": { bgcolor: "var(--accent-ink)" },
              "&.Mui-disabled": { bgcolor: "var(--panel-2)", color: "var(--muted)" },
            }}
          >
            <ArrowUpwardRoundedIcon fontSize="small" />
          </IconButton>
        )}
      </Box>
    </Box>
    <Box sx={{ display: "flex", justifyContent: "space-between", px: 1.5, pt: 0.75, fontSize: 12, color: "var(--muted)" }}>
      <span>{statusLeft}</span>
      <span>{statusRight}</span>
    </Box>
  </Box>
);

export default Composer;
