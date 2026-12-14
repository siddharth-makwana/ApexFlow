import { Box } from "@mui/material";
import AccountTreeRoundedIcon from "@mui/icons-material/AccountTreeRounded";

/** ApexFlow mark: an orange rounded square. */
const Logo = ({ size = 28, radius = 8 }: { size?: number; radius?: number }) => (
  <Box
    sx={{
      width: size,
      height: size,
      borderRadius: `${radius}px`,
      display: "grid",
      placeItems: "center",
      color: "#fff",
      background: "linear-gradient(145deg, #ff8a2a, #ff5a00)",
      boxShadow: "0 4px 14px rgba(255,90,0,0.28)",
      flexShrink: 0,
    }}
  >
    <AccountTreeRoundedIcon sx={{ fontSize: size * 0.58 }} />
  </Box>
);

export default Logo;
