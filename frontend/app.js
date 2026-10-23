const API = "http://127.0.0.1:8000";

document.getElementById("predict").addEventListener("click", async () => {
  const text = document.getElementById("text").value.trim();
  if (!text) return;

  const res = await fetch(`${API}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  const data = await res.json();
  document.getElementById("label").textContent = data.label;
  document.getElementById("confidence").textContent = (data.confidence * 100).toFixed(1) + "%";
  document.getElementById("result").classList.remove("hidden");
});