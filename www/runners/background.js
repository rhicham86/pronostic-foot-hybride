// Vérifie en arrière-plan si de nouveaux pronostics sont publiés.
addEventListener("checkProno", async (resolve, reject) => {
  try {
    const r = await fetch("__URL__?t=" + Date.now());
    if (!r.ok) throw new Error("HTTP " + r.status);
    const d = await r.json();
    const avant = CapacitorKV.get("maj");
    if (avant && avant.value && avant.value !== d.maj) {
      CapacitorNotifications.schedule([{
        id: 9001,
        title: "Pronostics mis à jour",
        body: d.matchs.length + " match(s) à venir. Données du " + d.maj + "."
      }]);
    }
    CapacitorKV.set("maj", d.maj);
    resolve();
  } catch (e) {
    console.error(String(e));
    reject(e);
  }
});
