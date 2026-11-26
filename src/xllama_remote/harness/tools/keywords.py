# SPDX-License-Identifier: MIT
"""Words people type for each built-in tool, in the reply languages xlr knows.

Tool retrieval is BM25 over a tool's name, description and parameters, all
in English, so an Italian "cerca online le ultime notizie" matched nothing
and the web tools were never offered (2026-11-26, ``/tools all`` on a
6-tool model). These words go in ``Tool.doc``: retrieval indexes it, the
model never sees it, so requests and their cached prefix do not change.

Keep each list to everyday content words a user would write (verbs and
nouns, with the common inflections), never function words ("che", "what",
"qué", "ici") and no word that is common English in another sense ("data",
"tag", "now"): with nine tools, a word only one tool lists weighs a lot;
"che ore sono" in get_current_time pulled the clock into "che tempo fa".
Repeats are removed when the words are attached (registry._builtin).
"""

from __future__ import annotations

SEARCH_TERMS: dict[str, str] = {
    "web_search": (
        "search web internet online google news latest today current price stock market "
        "cerca cercare ricerca online notizie ultime ultimo oggi attuale prezzo borsa azioni "
        "busca buscar búsqueda noticias últimas hoy actual precio bolsa acciones "
        "cherche chercher recherche actualités nouvelles dernières aujourd'hui prix bourse "
        "suche suchen recherchiere nachrichten neueste aktuell heute preis börse aktien "
        "pesquisa pesquisar procura notícias últimas hoje preço bolsa ações"
    ),
    "web_fetch": (
        "open page url link site website article read summarize http https "
        "apri aprire pagina sito link articolo leggi riassumi scarica "
        "abre abrir página sitio enlace artículo lee resume resúmela "
        "ouvre ouvrir page site lien article lis résume "
        "öffne öffnen seite webseite link artikel lies fasse zusammenfassen "
        "abra abrir página site link artigo leia resuma"
    ),
    "run_shell": (
        "run execute command shell terminal bash git npm make script "
        "esegui eseguire lancia comando terminale "
        "ejecuta ejecutar comando terminal "
        "exécute exécuter lance commande terminal "
        "führe ausführen befehl kommando terminal "
        "executa executar comando terminal"
    ),
    "write_file": (
        "create write new file save make "
        "crea creare scrivi scrivere nuovo file salva "
        "crea crear escribe escribir nuevo archivo guarda "
        "crée créer écris écrire nouveau fichier enregistre "
        "erstelle erstellen schreibe schreiben neue datei speichere "
        "cria criar escreve escrever novo arquivo salva"
    ),
    "edit_file": (
        "edit change modify replace fix update rename "
        "modifica modificare cambia sostituisci correggi aggiorna "
        "edita editar cambia modifica reemplaza corrige actualiza "
        "modifie modifier change remplace corrige "
        "bearbeite ändere ersetze korrigiere aktualisiere "
        "edita editar altera substitui corrige atualiza"
    ),
    "grep": (
        "find search grep files contain word text occurrence "
        "trova cerca file contengono parola testo "
        "encuentra busca archivos contienen palabra texto "
        "trouve cherche fichiers contiennent mot texte "
        "finde suche dateien enthalten wort text "
        "encontra procura arquivos contêm palavra texto"
    ),
    "list_dir": (
        "list files folder directory contents "
        "elenca file cartella contenuto "
        "lista archivos carpeta directorio contenido "
        "liste fichiers dossier répertoire contenu "
        "liste dateien ordner verzeichnis inhalt "
        "lista arquivos pasta diretório conteúdo"
    ),
    "read_file": (
        "read show open view print file contents "
        "leggi mostra apri visualizza contenuto file "
        "lee muestra abre ver contenido archivo "
        "lis montre ouvre affiche contenu fichier "
        "lies zeige öffne anzeigen inhalt datei "
        "lê mostra abre ver conteúdo arquivo"
    ),
    "get_current_time": (
        "time date today clock day hour "
        "ora ore adesso oggi orologio giorno "
        "hora fecha ahora hoy reloj día "
        "heure date maintenant aujourd'hui horloge jour "
        "uhrzeit datum jetzt heute uhr spät "
        "hora horas agora hoje relógio dia"
    ),
}
