import { Avatar, Box, IconButton, Menu, MenuItem, Tooltip, Typography } from "@mui/material";
import ChatBubbleOutlineRoundedIcon from "@mui/icons-material/ChatBubbleOutlineRounded";
import AutoAwesomeOutlinedIcon from "@mui/icons-material/AutoAwesomeOutlined";
import BuildOutlinedIcon from "@mui/icons-material/BuildOutlined";
import MicNoneRoundedIcon from "@mui/icons-material/MicNoneRounded";
import PersonOutlineRoundedIcon from "@mui/icons-material/PersonOutlineRounded";
import { useState, type ReactElement } from "react";
import { useAuth } from "./authContext";

export type RailTab = "chats" | "models" | "tools" | "voice";

const ITEMS: { id: RailTab; label: string; icon: ReactElement }[] = [
  { id: "chats", label: "Chats", icon: <ChatBubbleOutlineRoundedIcon /> },
  { id: "models", label: "Models", icon: <AutoAwesomeOutlinedIcon /> },
  { id: "tools", label: "Tools", icon: <BuildOutlinedIcon /> },
  { id: "voice", label: "Voice", icon: <MicNoneRoundedIcon /> },
];

const RailNav = ({ tab, onTab }: { tab: RailTab; onTab: (t: RailTab) => void }) => {
  const { user, signOut } = useAuth();
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  return (
    <Box
      component="nav"
      aria-label="Main"
      sx={{ width: 72, flexShrink: 0, display: "flex", flexDirection: "column", alignItems: "center", py: 1.5, gap: 1.25 }}
    >
      {ITEMS.map((item) => {
        const active = item.id === tab;
        return (
          <Box key={item.id} sx={{ textAlign: "center" }}>
            <IconButton
              aria-label={item.label}
              aria-pressed={active}
              onClick={() => onTab(item.id)}
              sx={{
                width: 40,
                height: 40,
                borderRadius: "12px",
                color: active ? "var(--accent-ink)" : "var(--muted)",
                background: active ? "var(--panel-2)" : "transparent",
                "&:hover": { background: "var(--panel-2)" },
              }}
            >
              {item.icon}
            </IconButton>
            <Typography sx={{ fontSize: 11, color: active ? "var(--text)" : "var(--muted)", mt: 0.25 }}>{item.label}</Typography>
          </Box>
        );
      })}
      <Box sx={{ flexGrow: 1 }} />
      <Tooltip title={user ? `${user.email} (${user.role})` : "Not signed in"}>
        <span>
          <IconButton aria-label="Account" disabled={!user} onClick={(e) => setAnchor(e.currentTarget)}>
            <Avatar sx={{ width: 34, height: 34, bgcolor: "var(--accent-soft)", color: "var(--accent-ink)" }}>
              {user ? user.email[0].toUpperCase() : <PersonOutlineRoundedIcon />}
            </Avatar>
          </IconButton>
        </span>
      </Tooltip>
      <Menu anchorEl={anchor} open={Boolean(anchor)} onClose={() => setAnchor(null)}>
        <MenuItem disabled sx={{ opacity: "1 !important", fontSize: 13 }}>
          {user?.email} · {user?.role}
        </MenuItem>
        <MenuItem
          onClick={() => {
            setAnchor(null);
            void signOut();
          }}
        >
          Sign out
        </MenuItem>
      </Menu>
    </Box>
  );
};

export default RailNav;
