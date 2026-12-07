// The Voice Team page in Guaardvark's web UI, and the voice team's terminal panel on every page
// (layout.header). See frontend/src/extensions.js there for the contract.
import React, { lazy } from "react";
import RecordVoiceOverIcon from "@mui/icons-material/RecordVoiceOver";

import TerminalDock from "./TerminalDock";

const VoiceTeamPage = lazy(() => import("./VoiceTeamPage"));
const VoiceTeamSettings = lazy(() => import("./VoiceTeamSettings"));

export default {
  routes: [{ path: "/voice-team", element: <VoiceTeamPage /> }],
  navGroups: [{ label: "Agents", items: [{ text: "Voice Team", icon: <RecordVoiceOverIcon />, path: "/voice-team" }] }],
  pageContext: { routeMap: { "/voice-team": { page: "Voice Team", entityType: null } } },
  // The team and the settings file, as a tab of Guaardvark's Voice Settings dialog
  voiceSettings: [{ id: "team", label: "Voice Team", component: VoiceTeamSettings }],
  // Floats over the page (fixed position), so it shows on every page and takes no room in the layout
  layout: { header: TerminalDock },
};
