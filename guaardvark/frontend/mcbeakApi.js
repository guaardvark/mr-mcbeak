// Calls to /api/mcbeak in the Guaardvark server.
import { BASE_URL, handleResponse } from "@/api/apiClient";

export const api = (path, options) =>
  fetch(`${BASE_URL}/mcbeak${path}`, options).then(handleResponse).then((d) => d.data || d);

export const put = (path, body) =>
  api(path, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
