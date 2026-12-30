const byId = (id) => document.getElementById(id);
const fileInput = byId("file");
const messages = byId("messages");
const questionInput = byId("question");
const sendButton = byId("send");

const ALL_DOCUMENTS = { document_id: "", filename: "All documents" };

let documents = [];
let selectedId = "";
// Sent with each question, so the server can resolve follow-ups such as "and why?".
let history = [];
const PROVIDERS = {
  ollama: { label: "Ollama", where: "Runs on this computer." },
  gemini: {
    label: "Gemini",
    where: "Runs at Google: the question and the excerpts are sent there.",
    takesKey: true,
  },
  anthropic: {
    label: "Anthropic",
    where:
      "Runs at Anthropic: the question and the excerpts are sent there. " +
      "The API is paid.",
    takesKey: true,
  },
};
let providers = [];
// What the settings dialog shows before "Save".
let draft = { provider: "", model: "" };
// Changes with each new chat, so a late answer is not added to the wrong one.
let chat = 0;
let waiting = false;
// The source whose page is open, to ignore pages that arrive after another click.
let openSource = null;
const sourceButtons = new Map();
// Files are indexed one at a time, in the order they were added.
let uploadQueue = Promise.resolve();

// Text always goes through textContent: file names and answers are not trusted HTML.
function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function icon(name) {
  const namespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(namespace, "svg");
  const use = document.createElementNS(namespace, "use");
  use.setAttribute("href", `#icon-${name}`);
  svg.append(use);
  return svg;
}

function iconButton(name, label, onClick) {
  const button = element("button");
  button.type = "button";
  button.setAttribute("aria-label", label);
  button.append(icon(name));
  button.addEventListener("click", onClick);
  return button;
}

async function send(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The server cannot be reached.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    // Validation errors have a list in "detail"; the others have a message.
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : "The request failed.");
  }
  return response;
}

const requestJson = async (path, options) => (await send(path, options)).json();

const jsonBody = (data) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data),
});

const showError = (text) => (byId("error").textContent = text);
const openLibrary = (open) => document.body.classList.toggle("library-open", open);

// Documents

function documentItem(item) {
  const radio = element("input");
  radio.type = "radio";
  radio.name = "document";
  radio.checked = item.document_id === selectedId;
  radio.addEventListener("change", () => {
    selectedId = item.document_id;
    updateChatState();
  });
  const label = element("label");
  label.title = item.filename;
  label.append(radio, item.filename);
  const row = element("li");
  row.append(label);
  if (item !== ALL_DOCUMENTS) {
    row.append(
      iconButton("close", `Delete ${item.filename}`, () => confirmDelete(item)),
    );
  }
  return row;
}

function updateChatState() {
  const isEmpty = documents.length === 0;
  byId("welcome-text").textContent = isEmpty
    ? "Drop a PDF anywhere on this page. Every answer links to the page it comes from."
    : "Every answer links to the page it comes from.";
  byId("welcome-upload").hidden = !isEmpty;
  questionInput.disabled = isEmpty;
  questionInput.placeholder = isEmpty
    ? "Add a PDF to start"
    : "Ask about your documents";
  updateSendButton();
}

function updateSendButton() {
  sendButton.disabled =
    waiting || documents.length === 0 || !questionInput.value.trim();
}

async function refreshDocuments() {
  documents = await requestJson("/api/documents");
  if (!documents.some((item) => item.document_id === selectedId)) selectedId = "";
  if (openSource && !documents.some((d) => d.document_id === openSource.document_id)) {
    closeViewer();
  }
  const items = documents.length ? [ALL_DOCUMENTS, ...documents] : [];
  byId("documents").replaceChildren(...items.map(documentItem));
  updateChatState();
}

function confirmDelete(item) {
  const dialog = byId("confirm");
  byId("confirm-name").textContent = item.filename;
  // Escape closes the dialog without setting a new value.
  dialog.returnValue = "cancel";
  dialog.onclose = async () => {
    if (dialog.returnValue !== "delete") return;
    try {
      await send(`/api/documents/${item.document_id}`, { method: "DELETE" });
      showError("");
      await refreshDocuments();
    } catch (error) {
      showError(error.message);
    }
  };
  dialog.showModal();
}

// Upload

function addFiles(files) {
  for (const file of files) {
    const row = element("li");
    const text = element("span", file.name, "upload-text");
    text.append(element("small", "Waiting…"));
    row.append(text);
    byId("uploads").append(row);
    uploadQueue = uploadQueue.then(() => uploadFile(file, row));
  }
}

async function uploadFile(file, row) {
  const detail = row.querySelector("small");
  detail.textContent = "Indexing…";
  const form = new FormData();
  form.append("file", file);
  try {
    const result = await requestJson("/api/documents", { method: "POST", body: form });
    await refreshDocuments();
    if (!result.already_indexed) {
      row.remove();
      return;
    }
    detail.textContent = `Already added as ${result.filename}`;
  } catch (error) {
    row.classList.add("failed");
    detail.textContent = error.message;
  }
  row.append(iconButton("close", `Dismiss ${file.name}`, () => row.remove()));
}

const hasFiles = (event) => event.dataTransfer?.types.includes("Files");

function setUpDragAndDrop() {
  // "dragleave" also fires between child elements, so count the levels.
  let depth = 0;
  const setDepth = (value) => {
    depth = value;
    document.body.classList.toggle("dragging", depth > 0);
  };
  addEventListener("dragenter", (event) => hasFiles(event) && setDepth(depth + 1));
  addEventListener(
    "dragleave",
    (event) => hasFiles(event) && setDepth(Math.max(0, depth - 1)),
  );
  // Without preventDefault the browser would open the file instead.
  addEventListener("dragover", (event) => hasFiles(event) && event.preventDefault());
  addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    setDepth(0);
    addFiles(event.dataTransfer.files);
    openLibrary(true);
  });
}

// Cited page

async function openPage(source) {
  if (source === openSource) return;
  openSource = source;
  const image = byId("page-image");
  const statusLine = byId("viewer-status");
  byId("viewer-title").textContent = `${source.filename}, page ${source.page}`;
  statusLine.textContent = "Opening the page…";
  image.hidden = true;
  byId("viewer").hidden = false;
  document.body.classList.add("viewer-open");
  updatePressedSources();
  try {
    const response = await send(
      `/api/documents/${source.document_id}/pages/${source.page}`,
      jsonBody({ passage: source.passage }),
    );
    const blob = await response.blob();
    if (source !== openSource) return;
    URL.revokeObjectURL(image.src);
    image.src = URL.createObjectURL(blob);
    image.hidden = false;
    byId("viewer-scroll").scrollTop = 0;
    const isHighlighted = response.headers.get("X-Passage-Found") === "true";
    image.alt = `Page ${source.page} of ${source.filename}`;
    if (isHighlighted) image.alt += `. Highlighted: ${source.passage}`;
    statusLine.textContent = isHighlighted
      ? ""
      : "The passage could not be located on this page.";
  } catch (error) {
    if (source === openSource) statusLine.textContent = error.message;
  }
}

function closeViewer() {
  openSource = null;
  byId("viewer").hidden = true;
  document.body.classList.remove("viewer-open");
  updatePressedSources();
}

function updatePressedSources() {
  for (const [button, source] of sourceButtons) {
    button.setAttribute("aria-pressed", source === openSource);
  }
}

// Settings

function savedChoice() {
  try {
    return JSON.parse(localStorage.getItem("answering")) ?? {};
  } catch {
    return {};
  }
}

// The saved choice, or the configured one when that can no longer be used.
function choice() {
  const saved = savedChoice();
  const provider =
    providers.find((p) => p.name === saved.provider && p.available) ??
    providers.find((p) => p.default);
  if (!provider) return {};
  const model = provider.name === saved.provider ? saved.model : "";
  return { provider: provider.name, model: model || provider.model };
}

function radioRow(name, value, checked, onChange, content) {
  const radio = element("input");
  radio.type = "radio";
  radio.name = name;
  radio.value = value;
  radio.checked = checked;
  radio.addEventListener("change", onChange);
  const label = element("label");
  label.append(radio, content);
  return label;
}

function renderSettings() {
  const current = providers.find((p) => p.name === draft.provider);
  if (!current) return;
  const tabs = providers.map((provider) => {
    const select = () => {
      draft = { provider: provider.name, model: provider.model };
      byId("custom-model").value = "";
      clearKey();
      renderSettings();
    };
    const name = provider.name;
    const tab = radioRow(
      "provider",
      name,
      name === draft.provider,
      select,
      PROVIDERS[name].label,
    );
    return tab;
  });
  byId("providers").replaceChildren(...tabs);
  const rows = current.models.map((model) => {
    const select = () => {
      draft.model = model;
      byId("custom-model").value = "";
    };
    return radioRow("model", model, model === draft.model, select, model);
  });
  byId("models").replaceChildren(...rows);
  const { takesKey } = PROVIDERS[current.name];
  byId("key").hidden = !takesKey;
  byId("api-key").placeholder = current.available
    ? "A key is set. Type to replace it"
    : "Paste your key";
  byId("custom").hidden = !current.available;
  byId("save-settings").disabled = !current.available;
  const notes = [PROVIDERS[current.name].where];
  if (current.name === "ollama") {
    notes.push(
      rows.length
        ? "Installed models were detected. Add more with: ollama pull <name>"
        : "No models detected. Is Ollama running?",
    );
  }
  if (takesKey) {
    notes.push("A typed key stays in the server's memory until it stops.");
  }
  const search = providers.find((p) => p.default);
  notes.push(`Searching the documents always uses ${PROVIDERS[search.name].label}.`);
  byId("settings-note").textContent = notes.join(" ");
}

function clearKey() {
  byId("api-key").value = "";
  byId("key-status").textContent = "";
}

async function useKey() {
  const input = byId("api-key");
  const key = input.value.trim();
  const { provider } = draft;
  // A disabled button means a check is already running.
  if (!key || byId("use-key").disabled) return;
  const statusLine = byId("key-status");
  statusLine.textContent = "Checking the key…";
  byId("use-key").disabled = true;
  try {
    await send(`/api/chat/providers/${provider}/key`, {
      ...jsonBody({ key }),
      method: "PUT",
    });
    input.value = "";
    await loadProviders();
    const added = providers.find((p) => p.name === provider);
    statusLine.textContent = `Key accepted: ${added.models.length} models.`;
    if (draft.provider === provider) {
      draft.model = added.model;
      renderSettings();
    }
  } catch (error) {
    statusLine.textContent = error.message;
  } finally {
    byId("use-key").disabled = false;
  }
}

function showChoice() {
  byId("model-name").textContent = choice().model ?? "Settings";
}

async function loadProviders() {
  try {
    providers = await requestJson("/api/chat/providers");
    showChoice();
  } catch (error) {
    showError(error.message);
  }
}

async function openSettings() {
  openLibrary(false);
  // Read again, so models installed since the page opened show up.
  await loadProviders();
  draft = choice();
  clearKey();
  const listed = providers.find((p) => p.name === draft.provider)?.models;
  byId("custom-model").value = listed?.includes(draft.model) ? "" : draft.model ?? "";
  renderSettings();
  const dialog = byId("settings");
  dialog.returnValue = "cancel";
  dialog.showModal();
}

function saveSettings() {
  // The key must not stay in the page after the dialog closes.
  byId("api-key").value = "";
  if (byId("settings").returnValue !== "save") return;
  const model = byId("custom-model").value.trim() || draft.model;
  localStorage.setItem(
    "answering",
    JSON.stringify({ provider: draft.provider, model }),
  );
  showChoice();
}

// Theme

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const next = theme === "dark" ? "light" : "dark";
  const button = byId("theme");
  button.replaceChildren(icon(next === "dark" ? "moon" : "sun"));
  button.setAttribute("aria-label", `Switch to ${next} mode`);
  button.title = `Switch to ${next} mode`;
}

// Chat

function answerParts(answer, sources) {
  // The capture group keeps citations and bold text, always at the odd positions.
  return answer
    .replace(/^[*-] /gm, "• ")
    .split(/(\[\d+\]|\*\*[^*\n]+\*\*)/)
    .map((part, index) => {
      if (index % 2 === 0) return part;
      if (part.startsWith("**")) return element("strong", part.slice(2, -2));
      const number = Number(part.slice(1, -1));
      const source = sources.find((item) => item.number === number);
      if (!source) return part;
      const button = element("button", number, "number");
      button.type = "button";
      button.setAttribute("aria-label", `Open source ${number}`);
      button.addEventListener("click", () => openPage(source));
      return button;
    });
}

function renderAnswer({ answer, found, sources }) {
  const article = element("article", "", found ? "answer" : "answer not-found");
  const text = element("p");
  text.append(...answerParts(answer, sources));
  article.append(text);
  if (!sources.length) {
    if (found) {
      article.append(
        element("small", "This answer cites no page. Check it in the document."),
      );
    }
    return article;
  }
  const list = element("ul", "", "sources");
  for (const source of sources) {
    const button = element("button");
    button.type = "button";
    button.append(
      element("span", source.number, "number"),
      element("span", `${source.filename} · p. ${source.page}`),
    );
    button.addEventListener("click", () => openPage(source));
    sourceButtons.set(button, source);
    const row = element("li");
    row.append(button);
    list.append(row);
  }
  article.append(list);
  return article;
}

async function askQuestion(event) {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question || sendButton.disabled) return;
  const currentChat = chat;
  const questionNode = element("p", question, "question");
  const thinking = element("p", "Reading your documents…", "thinking");
  byId("welcome").hidden = true;
  messages.append(questionNode, thinking);
  thinking.scrollIntoView({ block: "end" });
  questionInput.value = "";
  showError("");
  waiting = true;
  updateSendButton();
  try {
    const result = await requestJson(
      "/api/chat",
      jsonBody({
        question,
        document_id: selectedId || null,
        history,
        ...choice(),
      }),
    );
    if (currentChat !== chat) return;
    const answerNode = renderAnswer(result);
    thinking.replaceWith(answerNode);
    // The page of an earlier answer would look like the source of this one.
    if (!result.sources.length) closeViewer();
    updatePressedSources();
    answerNode.scrollIntoView({ block: "nearest" });
    history.push(
      { role: "user", content: question },
      { role: "assistant", content: result.answer },
    );
  } catch (error) {
    if (currentChat !== chat) return;
    // Give the question back, so it can be sent again without typing it.
    questionNode.remove();
    thinking.remove();
    byId("welcome").hidden = messages.children.length > 0;
    questionInput.value ||= question;
    showError(error.message);
  } finally {
    waiting = false;
    updateSendButton();
    questionInput.focus();
  }
}

function startNewChat() {
  chat += 1;
  history = [];
  messages.replaceChildren();
  sourceButtons.clear();
  closeViewer();
  byId("welcome").hidden = false;
  showError("");
  questionInput.focus();
}

fileInput.addEventListener("change", () => {
  addFiles(fileInput.files);
  // Without this, choosing the same file again would not trigger "change".
  fileInput.value = "";
});
byId("welcome-upload").addEventListener("click", () => fileInput.click());
byId("close-viewer").addEventListener("click", closeViewer);
// A click outside closes the page. Citations are excluded: they switch pages.
addEventListener("click", (event) => {
  if (!event.target.closest("#viewer, .number, .sources button, dialog")) closeViewer();
});
byId("open-library").addEventListener("click", () => openLibrary(true));
byId("backdrop").addEventListener("click", () => openLibrary(false));
byId("new-chat").addEventListener("click", () => {
  openLibrary(false);
  startNewChat();
});
byId("attach").addEventListener("click", () => fileInput.click());
byId("ask").addEventListener("submit", askQuestion);
questionInput.addEventListener("input", updateSendButton);
questionInput.addEventListener("keydown", (event) => {
  // isComposing: Enter also confirms accents and other input methods.
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  byId("ask").requestSubmit();
});
addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || document.querySelector("dialog[open]")) return;
  openLibrary(false);
  closeViewer();
});
byId("open-settings").addEventListener("click", openSettings);
byId("settings").addEventListener("close", saveSettings);
byId("use-key").addEventListener("click", useKey);
// "paste" fires before the text is in the field.
byId("api-key").addEventListener("paste", () => setTimeout(useKey));
byId("api-key").addEventListener("keydown", (event) => {
  // Enter would otherwise press "Cancel", the first button of the form.
  if (event.key !== "Enter") return;
  event.preventDefault();
  useKey();
});
byId("theme").addEventListener("click", () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("theme", theme);
  applyTheme(theme);
});
applyTheme(localStorage.getItem("theme") === "dark" ? "dark" : "light");
loadProviders();
setUpDragAndDrop();
updateChatState();
refreshDocuments().catch((error) => showError(error.message));
