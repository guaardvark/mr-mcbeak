import React, { useCallback, useEffect, useState } from "react";
import { Link as RouterLink } from "react-router-dom";
import { Alert, Button, Stack } from "@mui/material";
import SettingsIcon from "@mui/icons-material/Settings";
import PageLayout from "@/components/layout/PageLayout";
import * as coreExtensions from "@/extensions";
import { enablePlugin, startPlugin, stopPlugin } from "@/api/pluginsService";
import LiveStage from "./LiveStage";
import VoiceTeamSettings from "./VoiceTeamSettings";
import { api } from "./mcbeakApi";

const PLUGIN_ID = "mcbeak";
const STATUS_EVERY_MS = 5000;

// Guaardvark's Voice Settings dialog shows the team and settings as its Voice Team tab (index.jsx,
// voiceSettings). A Guaardvark from before the dialog took extension tabs has no such tab, and the
// page keeps them under the conversation.
const SETTINGS_IN_DIALOG = typeof coreExtensions.extensionVoiceSettings === "function";
const SETTINGS_LINK = "/settings#settings-voice-team";

const VoiceTeamPage = () => {
  const [status, setStatus] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const [switchError, setSwitchError] = useState(null);
  const [busy, setBusy] = useState(false);

  const loadStatus = useCallback(() => {
    api("/status").then((s) => { setStatus(s); setLoadError(null); })
      .catch((e) => setLoadError(e.message || "Guaardvark did not answer."));
  }, []);

  useEffect(() => {
    loadStatus();
    const timer = setInterval(loadStatus, STATUS_EVERY_MS);
    return () => clearInterval(timer);
  }, [loadStatus]);

  const switchListener = async (on) => {
    setBusy(true);
    setSwitchError(null);
    try {
      if (on) {
        await enablePlugin(PLUGIN_ID);
        await startPlugin(PLUGIN_ID);
      } else {
        await stopPlugin(PLUGIN_ID);
      }
    } catch (e) {
      setSwitchError(e.message || (on ? "The listener did not start." : "The listener did not stop."));
    } finally {
      setBusy(false);
      loadStatus();
    }
  };

  if (loadError) {
    // The backend loads extensions when it starts, so a freshly linked one has no route yet.
    return (
      <PageLayout title="Voice Team">
        <Alert severity="info">
          Guaardvark has not loaded Mr. McBeak yet. Restart Guaardvark, then open this page again. ({loadError})
        </Alert>
      </PageLayout>
    );
  }

  const running = Boolean(status && status.running);

  return (
    <PageLayout
      title="Voice Team"
      actions={SETTINGS_IN_DIALOG ? (
        <Button component={RouterLink} to={SETTINGS_LINK} variant="outlined" startIcon={<SettingsIcon />}>
          Team and settings
        </Button>
      ) : null}
    >
      <Stack spacing={3} sx={{ maxWidth: 1100 }}>
        <LiveStage
          running={running} busy={busy} canSwitch={Boolean(status)} onSwitch={switchListener}
          version={status && status.version} switchError={switchError}
        />
        {!SETTINGS_IN_DIALOG && <VoiceTeamSettings />}
      </Stack>
    </PageLayout>
  );
};

export default VoiceTeamPage;
