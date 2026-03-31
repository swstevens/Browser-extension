const MENU_ID = "ai-image-check";
const SERVER_URL = "http://localhost:5000/predict";

browser.contextMenus.create({
  id: MENU_ID,
  title: "Check with AI Detector",
  contexts: ["image"],
});

browser.contextMenus.onClicked.addListener((info) => {
  if (info.menuItemId !== MENU_ID) return;

  const imageUrl = info.srcUrl;
  if (!imageUrl) {
    notify("AI Detector", "Could not retrieve image URL.");
    return;
  }

  fetch(SERVER_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url: imageUrl }),
  })
    .then((res) => {
      if (!res.ok) throw new Error(`Server responded with status ${res.status}`);
      return res.json();
    })
    .then((data) => {
      const label = String(data.label).toUpperCase();
      const pct = Math.round(Number(data.confidence) * 100);
      notify(
        `Image is ${label}`,
        `Confidence: ${pct}%`
      );
    })
    .catch((err) => {
      notify("AI Detector — Error", err.message || "Request failed.");
    });
});

function notify(title, message) {
  browser.notifications.create({
    type: "basic",
    iconUrl: "icons/icon96.png",
    title,
    message,
  });
}
