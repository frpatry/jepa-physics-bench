# Un vrai bras pour le bébé — page de conception (25 déc. 2026)

Page à valider. Rien n'est codé ni lancé pour l'entraînement. L'idée est de l'user (« le bras fait lui aussi contact ; il devrait être visible, articulé, et sa sensation considérée ; commande par les angles »). Les propositions de détail sont les miennes ; les décisions à prendre sont en fin de page.

## 1. Pourquoi maintenant

- **Aujourd'hui le bras n'existe pas.** Le bébé a une main (un carré blanc qui flotte) et une épaule fixe sous l'image qui ne sert qu'à limiter la portée. Entre les deux : rien de visible, rien qui touche, rien de senti. Son « sens du bras » est en réalité la position de la main.
- **Le verrou du moment est « se placer ».** Il lit dans l'image de fin quel objet doit bouger et de combien, pas vers où (mesures du 25 déc.). Avec une main qui flotte, tous les côtés d'approche se valent. Avec un bras qui vient du bas, le côté d'approche devient un fait du corps : pour ramener un objet vers soi, il faut passer la main derrière sans le balayer avec l'avant-bras.
- **Le nouveau jeu (gestes libres, 4–5 objets) change de sens avec un bras.** Un bras qui traverse 4–5 objets les touche tout le temps. Autant l'apprendre avec le bon corps.

## 2. Le corps

| Élément | Proposition |
|---|---|
| Épaule | Fixe, sous le bas de l'image (comme aujourd'hui), hors champ. |
| Segments | Deux : le bras (épaule → coude) et l'avant-bras (coude → main). La main reste au bout. |
| Longueurs | Tirées par film, comme la portée aujourd'hui : le bras tendu atteint 70 à 90 % de la table, donc certains objets restent hors de portée. Les deux segments de longueur voisine. |
| Coude | Ne plie que d'un côté, comme un vrai bras (c'est un bras droit ou un bras gauche, tiré par film). Butées : presque tendu à presque replié. |
| Épaisseur | Environ la moitié de la largeur de la main (≈ 2 px sur 32). |

## 3. La commande : les angles

- **Il veut deux choses à chaque instant** : la vitesse de rotation de l'épaule et celle du coude. Plus de « déplacement voulu de la main ».
- **Comme aujourd'hui, la volonté n'entre que dans le prédicteur**, jamais dans l'encodeur.
- **Commande ≠ mouvement réel** quand le bras est bloqué (butée du coude, objet lourd, bord de la table) : c'est là qu'il découvre le contact et ses limites.
- **Vitesses bornées** pour que la main n'aille pas plus vite qu'aujourd'hui (3,2 px par image au maximum).
- **Conséquence :** aller tout droit n'est plus un geste simple. Une rotation de l'épaule seule trace un arc. C'est plus dur à apprendre, et c'est ce qu'un bébé apprend.

## 4. Les contacts

- **Tout le bras pousse** : main, avant-bras, bras. Même physique qu'aujourd'hui (formes, frottement, masse), appliquée aux trois.
- **Un objet lourd résiste** au bras comme à la main.
- **Les objets passent sous rien** : le bras est sur la table, il ne survole pas.

## 5. Les sens (toujours cohérents entre eux)

| Sens | Aujourd'hui | Avec le bras |
|---|---|---|
| Vue | Main = carré blanc. | Bras dessiné couleur peau, main plus claire au bout. Le bras cache les objets qu'il recouvre. La partie hors champ n'est pas vue. |
| Sens du bras | Position et déplacement de la main. | Angles de l'épaule et du coude, et leurs vitesses réelles (bruités). Il ne reçoit plus la position de la main : il doit la déduire, comme un bébé. |
| Toucher | 4 côtés de la main × (choc, appui). | Inchangé pour la main ; en plus, 2 côtés de l'avant-bras et 2 côtés du bras × (choc, appui). La rémanence du contact est gardée. |
| Ouïe | Froissement quand la main bouge, chocs, frottements. | Inchangée (le froissement suit le mouvement du bras entier). |

Règle gardée : un sens peut manquer, jamais mentir. Pas de bras effacé de l'image pendant qu'il pousse.

## 6. Le jeu

- **Gestes libres, en angles** : vitesses d'épaule et de coude tirées au hasard, sans rapport avec les objets ni avec le toucher. Longs et courts, lents et rapides (un quart de gestes lents gardé pour le dosage), sans pause imposée.
- **4 à 5 objets** posés devant lui, de formes variées, au repos, à frottement.
- **Aucun comportement scripté** : pas de visée d'objet, pas de poussée déclenchée par le contact, pas de contournement dicté.
- **Avant tout entraînement, un comptage** (comme le 25 déc., sans GPU) : part de films où un objet est poussé par la main, par l'avant-bras, par le bras ; durée des contacts ; part de poussées « d'un autre côté ». Si la main ne pousse presque jamais parce que le bras balaie tout avant, on règle le nombre d'objets ou leur place avant de lancer.

## 7. L'ordre d'entraînement (tout repart de zéro)

Le parcours qui a marché est gardé : le corps avant les objets, la vue floue puis nette.

| Étape | Contenu | Ce qu'on vérifie avant de passer à la suivante |
|---|---|---|
| A. Mon bras | Bras seul, grand, qui gigote ; il entre et sort du champ. | La position de la main et du coude se lit dans ses latents (vue seule, puis sens du bras seul). |
| B. Je touche | 1–2 objets à portée, au repos. | Il distingue « ma main touche » de « mon avant-bras touche » ; l'objet se lit aussi bien que dans le bébé actuel (≈ 1 px). |
| C. Je joue | Jeu libre, 4–5 objets. | Objets lus malgré le bras qui les cache en partie ; nombre de paramètres qui apprennent affiché. |
| D. Film à trou | Comme aujourd'hui : image de maintenant, image de fin, il remplit ses angles entre les deux. Geste = angles suivants − angles sentis. | Bulletin des gestes, toujours sur trois lignes (hasard / sans image de fin / avec) : s'abstenir, atteindre, doser, se placer. |
| E. Jouer | Un objet, deux objets, puis Push-T. | D'abord « joue-t-il avec l'objet », la couverture ensuite. |

## 8. Ce qu'on perd et ce que ça coûte

- **Aucune copie existante ne sert** : l'œil n'a jamais vu de bras, le sens du bras et le toucher changent de forme, la commande change de nature.
- **Les mesures acquises sont à refaire** sur le nouveau corps (lecteur de la main à 0,94 px, bulletin, deux objets). Les scripts de mesure restent, adaptés.
- **Le calcul** : un œil complet puis un film à trou long, soit de l'ordre de ce qu'ont coûté ensemble l'œil actuel (70 000 pas) et le dernier film à trou (300 000 pas). À chiffrer en heures de GPU avant de lancer.
- **Le code** : nouveau monde (bras articulé, contacts des segments, rendu, sens), monde jouable pour les mesures, jeu libre en angles. L'ancien monde reste intact pour comparer.

## 9. Les risques, dits d'avance

1. **Commander par les angles est plus difficile.** La main ne va plus « là où je veux » d'un seul geste. Parade prévue : l'étape A dure tant que la main ne se lit pas bien à partir des angles.
2. **Le bras cache et dérange.** Il passe devant les objets et les balaie. Une poussée ratée abîme la scène. C'est voulu, mais Push-T devient plus dur.
3. **La finesse de l'image.** Un bras de 2 px sur une image de 32 px tient dans moins d'une case de l'œil (4 px). Une première mesure sur l'œil actuel est prête (`av_bras_vu.py`, voir point 10).
4. **La comparaison avec les autres travaux.** Push-T se joue d'ordinaire avec un simple rond, sans bras. Avec un bras, notre chiffre ne se compare plus directement.

## 10. Mesure préparée : son œil actuel verrait-il un bras ?

Question de l'user. Script prêt, pas lancé : `av_bras_vu.py`. Aucun entraînement du bébé.

- On dessine un bras articulé sur ses images habituelles. La longueur des segments et le côté du coude changent d'une scène à l'autre, pour que la direction de l'avant-bras ne se déduise pas de la position de la main : il faut voir le bras.
- On lit la direction de l'avant-bras dans ses latents, avec le bras dessiné et sans (plancher), et dans les pixels bruts (repère).
- On vérifie que le bras ne dérange pas ce qu'il lit déjà : position de sa main, position de l'objet.
- Les autres sens ne contiennent rien du bras aujourd'hui : rien à mesurer de ce côté.

## 11. Décisions à prendre

1. **Le coude plie d'un seul côté** (proposé) ou des deux ?
2. **Le sens du bras ne donne plus la position de la main**, seulement les angles (proposé) ?
3. **Portée** : comme aujourd'hui (70–90 % de la table) ou toute la table ?
4. **Push-T** : joué avec le bras (proposé, cohérent) ou avec un rond pour rester comparable ?
5. **Taille de l'image** : rester à 32 px, ou profiter du redémarrage pour passer à plus fin si la mesure du point 10 montre que le bras se voit mal ?
6. **Un bras ou deux** : un seul pour commencer (proposé).


## 12. Décisions prises (user, 25 déc. 2026)
1. Coude d'un seul côté, comme un bras. 2. Sens du bras = les angles seulement (« comme un vrai bras »). 3. Portée comme aujourd'hui. 4. Push-T avec le bras. 5. Image 32 px. 6. Un seul bras.
7. Jeu libre avec 4–5 objets ; le côté d'approche (6–8 % de placements par la main seule) est accepté tel quel.

À voir plus tard (remarques de l'user) : que le bras puisse venir du côté droit ou du côté gauche (épaule placée à gauche ou à droite selon le film) ; profondeur et hauteur = une autre histoire.

## 13. État (25 déc. soir)
- Monde : `av_bras0.py` (`gen_bras`, étapes 0a–0e par `gen_bras_stage`, mobile de l'étape 0c compris). Branché dans `av_phase0.py` par `--bras 1` (toucher 16 valeurs, sens du bras et volonté en angles). Recette : `run_bras.sh`.
- Essai court sur L4 : démarre sans erreur. Vitesse 0,61 pas par seconde → étape A (0a + 0b, 14 000 pas) ≈ 6 h 30 ≈ 18 unités Colab ; parcours complet (70 000 pas) ≈ 32 h ≈ 87 unités sur L4.
- Arrêté au pas ~800 faute d'unités (1,44 restante) : rien de sauvegardé, à relancer quand les crédits sont là (`bash run_bras.sh` ; `--stop_at 14000` pour l'étape A seule).
- Pas encore fait : l'imagination par objet avec le bras (elle suppose l'ancien toucher à 8 valeurs), les scripts aval (film à trou, jeu), la mesure de l'enfoncement du bras dans les objets.
