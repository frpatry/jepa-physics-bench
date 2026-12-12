# Bébé — nos acquis, nos impasses, la suite (tenu à jour ; dernière mise à jour : 12 déc. 2026)

But de cette page : ne pas se perdre. **Avant de proposer un essai, vérifier ici qu'il n'a pas déjà été fait.**
Le détail daté de chaque mesure est dans le journal de mémoire (`cl-colab-credits-out.md`).

## 1. Où on en est, en trois phrases

- On a un bébé (bebe4) qui **joue avec l'objet** : il va vers lui, le pousse, revient, le contourne. Il n'est pas bon à Push-T avec son imagination (≈ 10–20 % de couverture finale).
- Avec le **vrai monde à la place de son imagination**, le même œil et le même coût amènent le T à **~70–74 %** de couverture. Son œil et sa façon de juger sont donc bons.
- Le verrou est **l'imagination** : ce qu'elle dit de l'objet après une poussée n'est pas assez fiable pour choisir les gestes.

## 2. Les belles trouvailles (acquis, à garder)

### L'œil et les sens
- **Perception** : l'œil situe l'objet à ~0,8 px ; il relie ses gestes à ce qu'il voit, sent et entend ; il reconnaît le contact (sonde « l'objet va bouger » 0,95–0,97).
- **Parcours d'apprentissage qui marche** : sens d'abord, vue floue puis nette, jeu libre puis **jeu de poussée** (le jeu libre seul ne contenait presque pas de poussées), objets inertes, jamais d'incohérence entre les sens.
- **Le tremblement des latents s'efface par la moyenne** (idée de l'user, 9 déc.) : un objet au repos « tremble » dans les latents au hasard d'une image à l'autre ; moyenner n images divise ce bruit par √n (0,148 → 0,102 → 0,074 → 0,057 pour 1, 2, 4, 8 images) sans toucher au signal d'un déplacement. Le signal d'1 px passe de 0,6 à 1,6 fois le bruit.
- **Chez bebe4, chaque case porte la scène entière** (11 déc.) : avec un quart de l'image on retrouve l'objet à 2 px, même s'il est loin de ce quart. L'information est là, mais pas rangée « dans les cases de l'objet ».
- **L'œil-cible voit les 16 images d'un coup, futur compris** (9 déc.) : une autre suite du film change tous les latents de 0,27–0,29. À garder en tête pour toute mesure.
- **L'œil local JUGE au moins aussi bien que bebe4** (12 déc., vrai monde, plans de 16 gestes, 6 ép.) : couverture finale 77 % (bebe4 ~70 %), ≥ 80 % dans 4/6, 1 réussite ≥ 95 %, poussées qui rapprochent 80 %. Journal `jeu_vrai_loc_h16.log`, GIF `gifs_jeu_vrai_loc_h16/`.
- **Œil local (bebe5loc, 12 déc.)** : l'objet habite enfin ses cases, perception égale ou meilleure que bebe4, et un objet qui bouge change ses cases **×2,2** le bruit (bebe4 : +14 % seulement).

### L'imagination
- **Résumé de scène (12 déc.) : ce qui tient** — une tête sur l'œil local gelé suit SA main (1,9 px, mieux que la moyenne des cases 3,2 px), écoute ses gestes (gestes d'un autre : 4–18 %), et ses sens imaginés annoncent le contact à venir (0,80–0,87). En jouant EN SENTANT (ses vrais sens à chaque pas) il suit mieux sa main qu'en imaginant (73–80 % contre 57–61 %).
- **Imagination pas à pas par objet** (idée de l'user, nov.) : la première à déplacer un objet poussé dans la bonne direction (+0,8 à +0,96), à 50–70 % de l'ampleur au mieux.
- **Le module SAIT la poussée** (6–7 déc.) : sa proposition brute vaut ~0,9 à 1 fois le vrai déplacement ; c'est le « frein chose » qui la divise par 4. Avec une sonde « bouge » × sa proposition : 111 % d'ampleur et objet immobile à 0,04 px. Ce qu'il sait suffit ; c'est la forme du module qui gâche.
- **La perte paie le vrai déplacement, mais faiblement** (9 déc.) : −15 à −25 % d'erreur sur ~1 % des cases. L'objet qui bouge = 0,74 % des cases, 1 % de la perte ; 98 % du gradient vient de la main.
- **Le levier d'ampleur = faire peser les cases qui changent vraiment** (`--chg_w 2`, idée de l'user) : 85–90 % d'ampleur. Son prix : l'objet immobile dérive de ~1,2 px.

### Le planificateur et le coût
- **Son coût est bon sur de vraies images** (10 déc.) : il grandit régulièrement avec la distance au but, l'angle compte pour finir.
- **« But avec ma main là où elle sera »** (`--goal_hand 2`) : supprime le raccourci « poser la main sur le but ». Le coût redevient vrai (T au but = meilleur futur dans 94–100 % des cas).
- **Plans longs + s'engager** (idée de l'user « accepter de perdre pour gagner plus tard ») : coût sur la fin du plan, 4 morceaux, 4 gestes joués avant de replanifier. Vrai monde : 34 % à 8 gestes, 55 % à 12, ~70 % à 16, ~74 % à 18. Premier T à 0,1 px du but au bon angle.
- **Il joue** (9 déc., module chgfl) : gestes qui bougent l'objet 19 % (au lieu de 6 %), 3,9 poussées par épisode, 2 côtés dans 80 % des épisodes.

## 3. Déjà essayé, sans succès — ne pas refaire tel quel

| Essai | Résultat |
|---|---|
| Imagination globale d'origine (prédicteur du bébé, nov.) | objet figé dès le 1er pas |
| 3ᵉ perte ciblée (flux, mouvement commun), plus de poussées dans les données | rien |
| Décision franche « bouge / ne bouge pas » dans le bébé | éteint l'imagination (2 fois) |
| Fiabilité variable + jeu varié | neutre |
| Surpoids des cases qui changent dans le bébé (`--oi_chg_w`, 5 déc.) | 80k ≈ ancien 110k, « pas de breakthrough » |
| Retouches du module : fond ancré, flou libre, frein saturé (anchor 3), « ça bouge » (move), tête bouge × direction (head 1, 2), main sentie (self_hand), perte par groupe (grp_w), coût à sens unique (mag_w) | aucun gain d'ampleur, ou dérive |
| Cibles moyennées seules (`--tavg 4`) | rien sur l'ampleur |
| Chaque baisse de la dérive de l'immobile | a coûté l'ampleur, et l'inverse |
| Coût : main sans poids (`thing_cost 2`), coût à chaque pas (`gh_mode 2`), coût qui grandit avec le temps | échec ou sans effet |
| Moyenner les plans (3 formes) | la main ne va plus nulle part |
| Lecteurs de l'imaginé : écart corrigé du fond, juges 3 et 4 | plafonnent ; ⚠ mesurés avec le module d'imagination NON chargé (bug 9–11 déc.) |
| Contraste de scène sur le module par case (pilote 11 déc.) | apprend sa tâche (8 → 51 %), ne passe pas à Push-T |
| Œil local : son imagination telle quelle (12 déc.) | 2 % de l'ampleur au pas 75 000 |
| Œil local : module seul sur l'œil gelé 70k, meilleure recette de déc. (`oiloc70_g0`, 3000 pas, 12 déc.) | objet poussé 0,38 px pour 5,2 (cos +0,14), pire que recopier + horloge (0,091 / 0,086) ; rien dès le pas 500 alors que bebe4 donnait 85 % |
| Résumé de scène v1 (`av_resume.py`, 12 déc. ; un vecteur, contraste entre toutes les images du lot) | désigne la bonne image à 98–100 % par l'HORLOGE et l'identité de la scène ; objet lu de pire en pire (3,8 → 4,7 px), gestes ignorés |
| Résumé de scène v2 (horloge retirée, contraste dans SA scène, sens annoncés, yeux seuls, imaginer / jouer en sentant) | main acquise (1,9 px, imaginée 60–80 %, écoute ses gestes), contact à venir annoncé 0,80–0,87, MAIS objet perdu (5,5 → 5,8 px, moyenne des cases 3,6 px) ; un reste d'horloge propre à la scène revient (87 % même avec les gestes d'un autre) |
| Résumé de scène v3 (+ redire les latents de chaque case, 4 regards sur moitiés de cases) | EN COURS (run de 20 000 pas, demandé par l'user). ⚠ Mes examens v1–v3 utilisaient un lecteur LINÉAIRE qui lisait mal : avec un lecteur fin (`av_resume_diag.py`, pas 10 000) le vrai résumé donne l'objet à 2,5 px (plafond cases 1,7) et 79–94 % du déplacement d'un objet poussé ; l'IMAGINÉ déplace l'objet poussé 4–8 px à 65 % (cos +0,85). Restes : immobile dérive 3 px ; gestes d'un autre presque autant (47 %, +0,74) ; « en sentant » aide la main (86 %) mais abîme l'objet (55 %, +0,56). Les « objet perdu » des lignes v1–v2 ci-dessus sont à relire avec cette réserve, déplacement de l'objet ni lu (≈ 20 %) ni imaginé (≈ 0) ; les 4 regards font les mêmes erreurs → la moyenne n'apporte rien (0,172 = 0,172) ; œil non local derrière partout |

Mesures à ne plus reproposer : proximité main / objet comme cause de la dérive (faite le 7 déc.) ; « transport à la main » des latents (l'outil abîme les bords).

## 4. Erreurs de méthode à ne pas répéter

- **Vérifier l'instrument avant de conclure (12 déc.)** : un lecteur linéaire disait « le résumé perd l'objet » (0 % du déplacement) alors qu'un lecteur fin en lisait 76–91 %. Toujours comparer le lecteur à un plafond (le même lecteur sur les cases de l'œil) et à un plancher. Et ne pas conclure sur un quart de run : l'user a dû demander de continuer.
- Juger trop tôt (pas 10 000 de l'œil local ; 30 situations au lieu de 80).
- Après un changement de chargement, vérifier qu'un chiffre CHANGE quand on change de fichier.
- Deux lancements identiques diffèrent de ±10 points sur 6 épisodes.
- Colab se déconnecte « pour inactivité » : surveiller, garder les tests au premier plan.
- Proposer comme neuve une idée déjà dans le journal : relire cette page d'abord.

## 5. Ce qui reste ouvert (dans l'ordre)
1. **Les deux yeux jugent bien (70–77 % avec le vrai monde) ; aucune imagination « par case » ne marche**, ni sur l'œil non local (ampleur contre dérive), ni sur l'œil local (rien ne bouge). Le transport de cases est donc à abandonner comme construction.
2. **Nouvelle façon d'utiliser les latents** (idée de l'user) — imaginer dans un **résumé de la scène** (petit lecteur à attention sur toutes les cases, appris sur le jeu libre par contraste, sans étiquettes), au lieu des 64 cases une par une. Jamais essayé. À décider : sur quel œil (local = cibles propres ×2,2 ; bebe4 = plus avancé, 80k). Risque à mesurer avant de jouer : que le résumé garde la main et oublie l'objet.
3. Jamais lancé : cible locale seule (`--loc_tgt 1`, option 2).
4. Jamais refait proprement : un juge qui lit l'imaginé, avec le module bien chargé.
