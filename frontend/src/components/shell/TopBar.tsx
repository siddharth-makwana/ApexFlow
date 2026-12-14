import { Box, IconButton, Tooltip, Typography } from "@mui/material";
import MenuOpenRoundedIcon from "@mui/icons-material/MenuOpenRounded";
import ContentCopyRoundedIcon from "@mui/icons-material/ContentCopyRounded";
import ViewSidebarOutlinedIcon from "@mui/icons-material/ViewSidebarOutlined";
import LightModeOutlinedIcon from "@mui/icons-material/LightModeOutlined";
import DarkModeOutlinedIcon from "@mui/icons-material/DarkModeOutlined";
import Logo from "./Logo";
import { useColorMode } from "./colorMode";

const TopBar = ({
  title,
  onToggleLeft,
  onToggleRight,
  onCopy,
  realtime,
  online,
}: {
  title: string;
  onToggleLeft: () => void;
  onToggleRight: () => void;
  onCopy: () => void;
  realtime: boolean;
  online: boolean;
}) => {
  const { mode, setMode } = useColorMode();
  const seg = (m: "light" | "dark", icon: JSX.Element, label: string) => (
    <IconButton
      size="small"
      aria-label={label}
      aria-pressed={mode === m}
      onClick={() => setMode(m)}
      sx={{
        borderRadius: "9px",
        color: mode === m ? "var(--accent-ink)" : "var(--muted)",
        background: mode === m ? "var(--panel)" : "transparent",
        boxShadow: mode === m ? "var(--shadow)" : "none",
      }}
    >
      {icon}
    </IconButton>
  );
  return (
    <Box component="header" sx={{ height: 52, px: 1.5, display: "flex", alignItems: "center", gap: 1.25, flexShrink: 0 }}>
      <Tooltip title="Toggle sidebar">
        <IconButton aria-label="Toggle sidebar" onClick={onToggleLeft} sx={{ color: "var(--muted)" }}>
          <MenuOpenRoundedIcon />
        </IconButton>
      </Tooltip>
      <Logo size={26} radius={8} />
      <Typography className="display-font" sx={{ fontWeight: 700, fontSize: 17 }}>
        ApexFlow
      </Typography>
      <Typography sx={{ color: "var(--muted)", fontSize: 14, ml: 0.5, minWidth: 0 }} noWrap>
        Chats / <Box component="span" sx={{ color: "var(--text)" }}>{title}</Box>
      </Typography>
      <Box sx={{ flexGrow: 1 }} />
      <Tooltip title={`${online ? "Online" : "Offline"} · realtime ${realtime ? "on" : "off"}`}>
        <Box
          aria-label="Connection status"
          sx={{ width: 8, height: 8, borderRadius: "50%", bgcolor: online ? (realtime ? "#22c55e" : "#f59e0b") : "#ef4444", mr: 0.5 }}
        />
      </Tooltip>
      <Box sx={{ display: "flex", gap: 0.25, p: 0.4, borderRadius: "12px", bgcolor: "var(--panel-2)", border: "1px solid var(--border)" }}>
        {seg("light", <LightModeOutlinedIcon fontSize="small" />, "Light theme")}
        {seg("dark", <DarkModeOutlinedIcon fontSize="small" />, "Dark theme")}
      </Box>
      <Tooltip title="Copy the latest answer">
        <IconButton aria-label="Copy latest answer" onClick={onCopy} sx={{ color: "var(--muted)" }}>
          <ContentCopyRoundedIcon fontSize="small" />
        </IconButton>
      </Tooltip>
      <Tooltip title="Toggle side panel">
        <IconButton aria-label="Toggle side panel" onClick={onToggleRight} sx={{ color: "var(--muted)" }}>
          <ViewSidebarOutlinedIcon />
        </IconButton>
      </Tooltip>
    </Box>
  );
};

export default TopBar;
