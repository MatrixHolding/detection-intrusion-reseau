// La page ne calcule aucun verdict : elle affiche ce que renvoie le serveur local. Tout texte passe par textContent.

const $ = (id) => document.getElementById(id);
const entier = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });
const decimal = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 2 });
const pourcent = new Intl.NumberFormat("fr-FR", { style: "percent", maximumFractionDigits: 1 });
const format = (options) => new Intl.DateTimeFormat("fr-FR", { timeZone: "UTC", ...options });
const horloge = format({ hour: "2-digit", minute: "2-digit", second: "2-digit" });
const minutes = format({ hour: "2-digit", minute: "2-digit" });
const jourEntier = format({ day: "numeric", month: "long", year: "numeric" });
const jourCourt = format({ day: "2-digit", month: "2-digit", year: "numeric" });
const heure = (us) => horloge.format(us / 1000);
const etroit = matchMedia("(max-width: 960px)");

const FAMILLES = {
  "Balayage": "Une machine essaie beaucoup de ports pour trouver ceux qui répondent.",
  "DoS": "Une machine occupe un serveur pour qu'il ne réponde plus aux autres.",
  "DDoS": "Plusieurs machines visent le même serveur en même temps.",
  "Force brute": "Des mots de passe sont essayés les uns après les autres.",
  "Web": "Des requêtes cherchent une faille dans un site.",
  "Botnet": "Une machine infectée prend ses ordres auprès d'un serveur.",
  "Infiltration": "Une machine du réseau a été prise et sert de point de départ.",
  "Heartbleed": "Une faille d'OpenSSL sert à lire la mémoire du serveur.",
};
const PAR_PAGE = 100;

let resultat = null, choisie = null, filtre = "", montrees = PAR_PAGE, tailleMax = Infinity;

function el(balise, proprietes = {}, ...enfants) {
  const e = document.createElement(balise);
  for (const [cle, valeur] of Object.entries(proprietes)) {
    if (cle === "style") for (const [p, v] of Object.entries(valeur)) e.style.setProperty(p, v);
    else if (cle.startsWith("aria-")) e.setAttribute(cle, valeur);
    else e[cle] = valeur;
  }
  e.append(...enfants.filter((x) => x !== null));
  return e;
}
const pluriel = (n, un, plusieurs = un + "s") => `${entier.format(n)} ${n > 1 ? plusieurs : un}`;

// ---------------------------------------------------------------- Lancer une analyse

async function lancer(nom, url, corps, taille = 0) {
  const depart = Date.now();
  const boutons = document.querySelectorAll(".bande button, .bande input");
  const dire = () => { $("etat").textContent = `Analyse de ${nom} : ${Math.round((Date.now() - depart) / 1000)} s`; };
  boutons.forEach((b) => { b.disabled = true; });
  resultat = null;
  $("erreur").hidden = $("resultat").hidden = true;
  $("etat").hidden = false;
  dire();
  const compteur = setInterval(dire, 1000);
  try {
    if (taille > tailleMax) throw new Error("capture de plus de 1 Go, à analyser avec « ids detecter »");
    const reponse = await fetch(url, { method: "POST", body: corps });
    const donnees = await reponse.json().catch(() => ({}));
    if (!reponse.ok) throw new Error(donnees.erreur ?? `le serveur a répondu ${reponse.status}`);
    afficher(donnees);
  } catch (e) {
    $("erreur").textContent = e instanceof TypeError
      ? "Le serveur local ne répond plus. Relancez « ids servir »."
      : `Analyse impossible de ${nom} : ${e.message}.`;
    $("erreur").hidden = false;
  } finally {
    clearInterval(compteur);
    $("etat").hidden = true;
    boutons.forEach((b) => { b.disabled = false; });
  }
}

function deposer(fichier) {
  if (!fichier) return;
  presser(null);
  const corps = new FormData();
  corps.append("capture", fichier);
  lancer(fichier.name, "/api/analyser", corps, fichier.size);
}

function presser(bouton) {
  document.querySelectorAll(".choix button").forEach((b) => b.setAttribute("aria-pressed", b === bouton));
}

function choix(nom, note, action) {
  const b = el("button", { type: "button", "aria-pressed": "false" }, el("b", { textContent: nom }), el("small", { textContent: note }));
  b.addEventListener("click", () => { presser(b); action(); });
  return b;
}

// ---------------------------------------------------------------- Afficher le résultat

function afficher(r) {
  resultat = r;
  filtre = "";
  montrees = PAR_PAGE;
  document.body.classList.add("lu");
  const n = r.alertes_total;
  $("titre-resultat").textContent = `${n ? pluriel(n, "alerte") : "Aucune alerte"} dans ${r.verite ? `le ${r.nom[0].toLowerCase()}${r.nom.slice(1)}` : r.nom}`;
  $("phrase").replaceChildren(...phrase(r));
  $("lecture").hidden = !n;
  $("resultat").hidden = false;
  dessinerFrise(r);
  dessinerFiltres(r);
  choisir(r.alertes[0] ?? null);
  $("titre-resultat").focus({ preventScroll: true });
}

function phrase(r) {
  const b = (t) => el("b", { textContent: t });
  const [jour, dernier] = [r.debut, r.fin].map((us) => jourEntier.format(us / 1000).replace(/^1 /, "1er "));
  const duree = jour === dernier ? ` Le ${jour}, de ${heure(r.debut)} à ${heure(r.fin)} (UTC).` : ` Du ${jour} à ${heure(r.debut)} au ${dernier} à ${heure(r.fin)} (UTC).`;
  const coupe = r.alertes_total > r.alertes.length ? ` Trop d'alertes pour les montrer toutes : voici les ${entier.format(r.alertes.length)} plus sûres.` : "";
  if (r.verite) {
    const v = r.verite;
    const attaques = v.attaques
      ? [b(`${entier.format(v.trouvees)} flux d'attaque trouvés sur ${entier.format(v.attaques)}`), ", "]
      : ["Aucune attaque ce jour-là, "];
    return [...attaques, b(`${pluriel(v.fausses, "flux normal signalé", "flux normaux signalés")} à tort`),
      ` sur ${entier.format(v.normaux)}. Seule la fin de chaque période est rejouée : le modèle a appris sur le début.`];
  }
  const muets = r.un_paquet ? ` ${pluriel(r.un_paquet, "flux d'un seul paquet n'a", "flux d'un seul paquet n'ont")} pas été ${r.un_paquet > 1 ? "jugés" : "jugé"}.` : "";
  const labo = !r.labo ? [] : r.labo.trouvees
    ? [b(`${pluriel(r.labo.trouvees, "flux d'attaque signalé", "flux d'attaque signalés")} sur ${entier.format(r.labo.attaques)}`), " envoyés dans le labo. "]
    : [b(`${pluriel(r.labo.attaques, "flux d'attaque manqué", "flux d'attaque manqués")}`), " : l'attaque jouée dans le labo n'est pas reconnue. "];
  return [...labo, b(`${pluriel(r.juges, "flux jugé", "flux jugés")}`), ` en ${decimal.format(r.secondes)} s, ${entier.format(r.flux_en_alerte)} en alerte.`, coupe, muets, duree];
}

// ---------------------------------------------------------------- La frise

function graduations(debut, fin, largeur) {
  const s = (fin - debut) / 1e6, place = (p) => Math.min(8, largeur / (p < 60 ? 98 : p < 86400 ? 74 : 136));
  const pas = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400].find((p) => s / p <= place(p)) ?? 86400 * Math.ceil(s / 86400 / place(86400));
  const ecrire = pas < 60 ? horloge : pas < 86400 ? minutes : jourCourt, sortie = [];
  for (let t = Math.ceil(debut / 1e6 / pas) * pas; t * 1e6 <= fin; t += pas) sortie.push([t * 1e6, ecrire.format(t * 1000)]);
  return sortie.length ? sortie : [[debut, heure(debut)]];
}

function dessinerFrise(r) {
  const c = r.chronologie, boite = $("frise");
  boite.replaceChildren();
  if (!c.length) return;
  const pas = c.length > 1 ? c[1].t - c[0].t : 1;
  const debut = c[0].t, fin = Math.max(c.at(-1).t + pas, r.alertes.reduce((m, a) => Math.max(m, a.fin), 0));
  const x = (t) => `${(100 * (t - debut)) / (fin - debut)}%`;
  const haut = Math.max(...c.map((k) => k.normaux + k.alertes));

  const colonnes = c.filter((k) => k.normaux + k.alertes).map((k) => {
    const partie = (n, classe) => (n ? el("i", { className: classe, style: { height: `${(100 * n) / haut}%` } }) : null);
    const t = el("div", { className: "tranche", style: { left: x(k.t), width: `${(100 * pas) / (fin - debut)}%` } },
      partie(k.alertes, "en-alerte"), partie(k.normaux, ""));
    return bulle(t, `${heure(k.t)} à ${heure(k.t + pas)}`, `${pluriel(k.normaux, "flux normal", "flux normaux")}, ${entier.format(k.alertes)} en alerte`);
  });
  boite.append(
    el("div", { className: "legende" }, el("span", { textContent: "flux jugés normaux" }), el("span", { className: "en-alerte", textContent: "flux en alerte" }),
      el("em", { textContent: `colonne la plus haute : ${entier.format(haut)} flux` })),
    el("div", { className: "nom volume", textContent: "Trafic" }), el("div", { className: "piste volume" }, ...colonnes));

  for (const famille of Object.keys(FAMILLES).filter((f) => r.alertes.some((a) => a.famille === f))) {
    const traits = r.alertes.filter((a) => a.famille === famille).map((a) => {
      const t = el("button", {
        type: "button", className: a.juste === false ? "trait fausse" : "trait", tabIndex: -1,
        style: { left: x(a.debut), width: `${(100 * (a.fin - a.debut)) / (fin - debut)}%` }, "aria-label": `${famille}, ${heure(a.debut)}, ${a.source} vers ${a.cible}`,
      });
      t.dataset.numero = a.numero;
      t.addEventListener("click", () => { if (filtre) filtrer(""); choisir(a, true); });
      return bulle(t, `${famille}${a.juste === false ? ", fausse alerte" : ""}`, `${heure(a.debut)} à ${heure(a.fin)}, ${a.source} vers ${a.cible}, ${pluriel(a.flux, "flux", "flux")}`);
    });
    boite.append(el("div", { className: "nom", textContent: famille }), el("div", { className: "piste ligne-famille" }, ...traits));
  }

  const axe = el("div", { className: "axe" });
  boite.append(axe);
  axe.append(...graduations(debut, fin, axe.clientWidth || 360).map(([t, texte]) => {
    const part = (t - debut) / (fin - debut), bord = (texte.length > 8 ? 46 : 36) / (axe.clientWidth || 360);
    return el("span", { textContent: texte, className: part < bord ? "debut" : part > 1 - bord ? "fin" : "", style: { left: x(t) } });
  }));

  const chiffres = el("details", {}, el("summary", { textContent: "Les chiffres de la frise" }));
  chiffres.addEventListener("toggle", () => {
    if (chiffres.querySelector("table")) return;
    chiffres.append(tableau(["Début (UTC)", "Flux normaux", "Flux en alerte"], c.map((k) => [heure(k.t), entier.format(k.normaux), entier.format(k.alertes)])));
  });
  boite.append(chiffres);
}

function tableau(titres, lignes) {
  const cellule = (balise) => (t, i) => el(balise, { textContent: t, className: i ? "n" : "" });
  return el("table", {}, el("thead", {}, el("tr", {}, ...titres.map(cellule("th")))), el("tbody", {}, ...lignes.map((l) => el("tr", {}, ...l.map(cellule("td"))))));
}

function bulle(cible, titre, texte) {
  const montrer = (e) => {
    const b = $("bulle");
    b.replaceChildren(el("b", { textContent: titre }), texte);
    b.hidden = false;
    b.style.left = `${Math.max(8, Math.min(e.clientX + 14, innerWidth - b.offsetWidth - 8))}px`;
    b.style.top = `${Math.max(8, e.clientY - b.offsetHeight - 14)}px`;
  };
  cible.addEventListener("pointermove", montrer);
  cible.addEventListener("pointerleave", () => { $("bulle").hidden = true; });
  return cible;
}

// ---------------------------------------------------------------- Liste et détail

const garder = () => resultat.alertes.filter((a) => (filtre === "fausses" ? a.juste === false : !filtre || a.famille === filtre));

function dessinerFiltres(r) {
  const compte = new Map();
  for (const a of r.alertes) compte.set(a.famille, (compte.get(a.famille) ?? 0) + 1);
  const fausses = r.alertes.filter((a) => a.juste === false).length;
  const boutons = [["", "Toutes", r.alertes.length], ...[...compte].sort((a, b) => b[1] - a[1]).map(([f, n]) => [f, f, n])];
  if (fausses) boutons.push(["fausses", "Fausses alertes", fausses]);
  $("filtres").hidden = boutons.length < 3;
  $("filtres").replaceChildren(...boutons.map(([valeur, nom, n]) => {
    const b = el("button", { type: "button", textContent: `${nom} (${entier.format(n)})`, "aria-pressed": valeur === filtre });
    b.dataset.filtre = valeur;
    b.addEventListener("click", () => { filtrer(valeur); choisir(garder()[0]); });
    return b;
  }));
}

function filtrer(valeur) {
  filtre = valeur;
  montrees = PAR_PAGE;
  $("filtres").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.filtre === filtre));
}

function choisir(alerte, defiler = false) {
  choisie = alerte;
  $("colonne").append($("detail"));  // sorti de la liste avant qu'elle soit refaite
  if (!alerte) { $("liste").replaceChildren(); return; }
  const lot = garder();
  montrees = Math.max(montrees, Math.ceil((lot.indexOf(alerte) + 1) / PAR_PAGE) * PAR_PAGE);
  $("liste").replaceChildren(...lot.slice(0, montrees).map(ligne));
  $("suite").hidden = lot.length <= montrees;
  $("suite").textContent = `Afficher la suite (${entier.format(lot.length - montrees)})`;
  document.querySelectorAll(".trait").forEach((t) => t.setAttribute("aria-current", t.dataset.numero === String(alerte.numero)));
  $("detail").replaceChildren(...detail(alerte));
  placerDetail();
  if (defiler) $("liste").querySelector('[aria-current="true"]').scrollIntoView({ block: "nearest" });
}

function placerDetail() {
  const courante = $("liste").querySelector('[aria-current="true"]');
  if (courante) (etroit.matches ? courante.parentNode : $("colonne")).append($("detail"));
}

function ligne(a) {
  const b = el("button", { type: "button", className: "ligne", "aria-current": a === choisie },
    el("span", { className: "heure", textContent: heure(a.debut) }),
    el("span", { className: "famille", textContent: a.famille }),
    el("span", { className: "route", textContent: `${a.source} vers ${a.cible}` }),
    el("span", { className: "compte", textContent: pluriel(a.flux, "flux", "flux") }),
    a.juste === false ? el("span", { className: "verdict", textContent: "Fausse alerte : aucune attaque connue dans ce groupe" }) : null);
  b.addEventListener("click", () => {
    choisir(a);
    $("liste").querySelector('[aria-current="true"]').focus({ preventScroll: true });
  });
  return el("li", {}, b);
}

function detail(a) {
  const ports = a.ports.join(", ") + (a.nombre_ports > a.ports.length ? ` et ${entier.format(a.nombre_ports - a.ports.length)} autres` : "");
  const autres = Object.entries(a.familles).filter(([f]) => f !== a.famille).map(([f, n]) => `${f} (${entier.format(n)})`).join(", ");
  const faits = [["Source", a.source], ["Cible", a.cible], [a.nombre_ports > 1 ? "Ports visés" : "Port visé", `${ports} (${a.protocole})`],
    ["De", `${heure(a.debut)} à ${heure(a.fin)} (UTC)`], ["Flux regroupés", entier.format(a.flux)], ["Score", a.score.toLocaleString("fr-FR", { maximumFractionDigits: 6 })]];
  if (autres) faits.push(["Aussi vu", autres]);
  return [
    el("h3", { textContent: a.famille }), el("p", { textContent: FAMILLES[a.famille] }),
    el("dl", {}, ...faits.flatMap(([nom, valeur]) => [el("dt", { textContent: nom }), el("dd", { textContent: valeur })])),
    el("h3", { textContent: "Ce qui a le plus pesé" }),
    ...a.raisons.map(raison),
  ];
}

// Règle graduée en logarithme : la barre grise couvre 9 flux normaux sur 10, le repère jaune est le flux jugé.
const echelle = (v) => Math.sign(v) * Math.log10(1 + Math.abs(v));

function raison(r) {
  const entete = el("p", {}, el("span", { textContent: r.variable }), el("b", { textContent: r.valeur }));
  if (!r.habituel) return el("div", { className: "raison" }, entete);
  const [v, b, h] = [r.x, r.bas, r.haut].map(echelle);
  const min = Math.min(v, b), etendue = Math.max(v, h) - min || 1;
  const x = (t) => 3 + (94 * (t - min)) / etendue;
  return el("div", { className: "raison" }, entete,
    el("div", { className: "regle", "aria-hidden": "true" },
      el("i", { style: { left: `${x(b)}%`, width: `${x(h) - x(b)}%` } }), el("u", { style: { left: `${x(v)}%` } })),
    el("small", { textContent: `9 flux normaux sur 10 : ${r.habituel}` }));
}

// ---------------------------------------------------------------- Ce que vaut le modèle

function dessinerModele(m) {
  if (!m.familles) return;
  const p = (texte, className = "") => el("p", { textContent: texte, className });
  const lignes = m.familles.map((f) => el("tr", {},
    el("td", { textContent: f.nom }), el("td", { className: "n", textContent: `${entier.format(f.trouves)} sur ${entier.format(f.total)}` }),
    el("td", { className: "n", textContent: pourcent.format(f.trouves / f.total) }),
    el("td", { className: "part", "aria-hidden": "true" }, el("i", { style: { width: `${(100 * f.trouves) / f.total}%` } }))));
  $("mesures").replaceChildren(
    el("div", {}, ...m.phrases.map((t, i) => p(t, i ? "" : "grand"))),
    el("table", {}, el("thead", {}, el("tr", {}, ...["Attaque", "Flux trouvés", "Part", ""].map((t, i) => el("th", { textContent: t, className: i === 1 || i === 2 ? "n" : "" })))),
      el("tbody", {}, ...lignes)));
  $("modele").hidden = false;
}

// ---------------------------------------------------------------- Départ

$("choisir").addEventListener("click", () => $("fichier").click());
$("fichier").addEventListener("change", (e) => { deposer(e.target.files[0]); e.target.value = ""; });
$("suite").addEventListener("click", () => { montrees += PAR_PAGE; choisir(choisie); });
etroit.addEventListener("change", placerDetail);
for (const type of ["dragover", "dragleave", "drop"]) {
  document.addEventListener(type, (e) => {
    e.preventDefault();
    $("depot").classList.toggle("survol", type === "dragover");
    if (type === "drop") deposer(e.dataTransfer.files[0]);
  });
}

const modele = await (await fetch("/api/modele")).json();
tailleMax = modele.taille_max;
$("exemples").append(...modele.exemples.map((e) => choix(e.nom, e.contenu, () => lancer(e.nom, `/api/exemples/${encodeURIComponent(e.fichier)}`))));
$("jours").append(...modele.jours.map((j) => choix(j.jour[0].toUpperCase() + j.jour.slice(1), j.contenu, () => lancer(j.jour, `/api/rejeu/${j.jour}`))));
document.querySelector('[aria-labelledby="t-labo"]').hidden = !modele.exemples.length;
dessinerModele(modele);
