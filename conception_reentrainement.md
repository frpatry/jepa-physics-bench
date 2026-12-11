# Réentraînement du bébé — ce que les mesures nous apprennent (11 déc. 2026)

Page à discuter. Rien n'est codé ni lancé. Les propositions sont les miennes ; les décisions sont en fin de page.

## 1. Ce qui marche et qu'on garde

- **L'œil** : avec un monde parfait à la place de l'imagination, le même œil et le même coût mènent le T à 55 % de couverture à 12 gestes et ~70 % à 16–18. La perception n'est plus le verrou.
- **Le parcours** : sens d'abord, vue floue puis nette, jeu libre, jeu de poussée, objets qui ne bougent pas seuls, aucune incohérence entre les sens.
- **Les règles** : cibles dans les latents seulement, pas d'imitation, pas d'étiquettes, rien appris sur Push-T.
- **L'imagination pas à pas par objet** : elle a été la première à déplacer un objet poussé (direction juste, environ la moitié de l'ampleur).

## 2. Ce qui manque — les trois constats du 10–11 déc.

| Constat | Mesure |
|---|---|
| **A. La scène imaginée après une poussée est tout-ou-rien.** Elle ressemble tantôt à la bonne arrivée, tantôt au T resté sur place ou parti à l'envers. Pire à 4 gestes qu'à 12. | T imaginé « pas bougé ou à l'envers » : 78 % (4 gestes), 78 % (8), 70 % (12). Aux trois quarts du vrai trajet ou plus : 16 %, 9 %, 23 %. Images : `ou_img_h4.png`, `ou_img_h12.png`. |
| **B. Quand rien ne bouge, la scène imaginée ne ressemble pas à « rien n'a bougé ».** | 13 à 42 % des cas, contre 93 à 98 % pour la vraie scène. |
| **C. Un contact à venir est imaginé comme une dégradation.** Au contact, les plans qui touchent sont jugés meilleurs ; dès 3 px d'écart ils sont jugés pires. | Portée suffisante (à 6–10 px, 35 à 49 % des plans essayés toucheraient le T), mais coût des plans qui touchent : −57 au contact, +21 à +48 entre 3 et 10 px. |

Conséquence commune, vue dans les GIF : une ou deux poussées, souvent dans la bonne direction mais non dosées, puis la main s'écarte et ne revient pas.

Ce que ces constats excluent : un meilleur lecteur. Quatre façons de noter l'imaginé (écart brut, écart corrigé du fond, deux juges appris) plafonnent toutes entre +0,2 et +0,4 d'accord avec la réalité, pour +0,6 avec le vrai monde.

## 3. Ce que je propose de changer

Une seule idée directrice : **l'imagination doit produire une scène que son œil reconnaîtrait**, pas seulement une scène proche en moyenne.

1. **Apprendre à distinguer les suites, pas seulement à s'en approcher** (répond à A, B et C).
   Aujourd'hui la seule perte est « l'imaginé ressemble au vrai latent de plus tard ». Une scène floue entre « pas bougé » et « poussé » la satisfait à moitié. J'ajoute une perte de contraste, toujours dans les latents : la scène imaginée pour un geste doit être plus proche de la vraie suite de ce geste que de « je ne fais rien » et que des suites d'autres scènes du lot.
   Appui : la même idée, appliquée aux sens imaginés en novembre, avait fait passer la lecture du contact de 0,83–0,90 à 0,96–0,97.
2. **Tous les horizons, courts compris** (répond à « pire à 4 gestes »). Entraîner à parts égales sur 1 à 12 gestes, et sur des suites qui partent de 3 à 10 px du contact.
3. **S'entraîner sur ses propres scènes imaginées, en sachant qu'elles le sont** (références « forcing »). Le passé donné au module est tantôt vu, tantôt imaginé, tantôt un mélange, et il reçoit en entrée le degré de fiabilité de chaque image.
4. **Plus tard, si 1–3 ne suffisent pas** : imaginer en deux temps (un brouillon grossier « qu'est-ce qui bouge, vers où », puis la scène fine), le planificateur ne lisant que le brouillon.

Ce que je ne change pas : l'œil, le parcours des étapes, le monde, les sens.

## 4. Critères fixés d'avance

Les instruments existent tous (`--where_diag`, `--reach_diag`, « plans qui poussent », GIF).

| Critère | Aujourd'hui | À atteindre |
|---|---|---|
| T imaginé aux trois quarts du vrai trajet ou plus (4 / 8 / 12 gestes) | 16 % / 9 % / 23 % | ≥ 60 % aux trois horizons |
| « Rien n'a bougé » reconnu quand le plan ne touche pas | 13–42 % | ≥ 80 % |
| Plans qui touchent jugés meilleurs entre 3 et 10 px | non (+21 à +48) | oui (signe inversé) |
| Accord avec la réalité sur les plans qui poussent (≥ 80 situations) | +0,2 à +0,35 | ≥ +0,45 (plafond +0,6) |
| Jeu : il revient pousser, de deux côtés, et les GIF le montrent | une ou deux poussées puis il part | ≥ 60 % de poussées qui rapprochent, contacts jusqu'à la fin |

La couverture du Push-T se lit après, pas avant.

## 5. Ordre de travail proposé

1. **Pilote court, œil gelé** (quelques heures sur A100) : réentraîner seulement le module d'imagination du bébé actuel avec les changements 1 à 3. Il dit vite si l'idée tient.
2. **Si le pilote passe les critères** : l'intégrer au grand entraînement de zéro, étape par étape.
3. **S'il ne passe pas** : on aura appris que le verrou est plus profond (les latents de l'œil eux-mêmes), et on discute du changement 4 ou de l'œil.

## 6. Décisions à prendre

1. **D'accord pour commencer par le pilote œil gelé** plutôt que par un grand entraînement de zéro ?
2. **Le contraste « contre quoi » ?**
   - Recommandé : contre « je ne fais rien » et contre les autres scènes du lot. Marche aussi sur de la vraie vidéo.
   - Plus fort mais propre au monde jouet : rejouer plusieurs gestes depuis la même scène sur des copies du monde. Un bébé réel ne peut pas le faire.
3. **Les critères du tableau** te conviennent-ils, ou veux-tu en ajouter un sur le jeu ?

## 7. Réserves

- Les chiffres de A reposent sur un contrôle qui ne passe bien qu'à 4 gestes (88 %) ; à 8 et 12 gestes il passe à 40 et 57 %.
- Les chiffres de C reposent sur 4 à 43 relevés par ligne.
- L'explication « pire à 4 gestes parce qu'il a surtout appris sur des enchaînements longs » n'est pas vérifiée.
- Le changement 1 peut échouer comme les pertes ciblées de novembre (D17s, D17t) ; la différence est qu'il vise le classement entre suites et non l'ampleur du déplacement.
