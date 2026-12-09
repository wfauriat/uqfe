# Construire un logiciel scientifique avec un essaim d'agents d'IA

<p class="sous-titre">Retour d'expérience sur une construction automatisée : simulateur d'écoulement, quantification des incertitudes et atelier graphique, réalisés en un après-midi sous supervision humaine</p>

<p class="meta">Version française, adaptée et complétée, du document <em>Workflow Companion</em> · Branche <code>uqfe-autom</code> · 9 décembre 2026 · Durée de la construction : 2 h 32 min</p>

<figure class="accroche">
<img src="figures/fr_accroche_sillage.png" alt="Sillage tourbillonnaire derrière un cylindre">
<figcaption>Un fluide s'écoule de gauche à droite dans un canal et contourne un petit cylindre. Au-delà d'une certaine vitesse, le sillage se met à osciller et libère des tourbillons alternés, tantôt au-dessus, tantôt au-dessous : c'est l'« allée de von Kármán », le phénomène qui fait chanter les câbles sous le vent. Ce champ a été calculé par le simulateur écrit pendant l'exercice décrit ici, sans recourir à aucun logiciel de simulation existant : cas DFG 2D-2 sur le maillage fin, 12 800 pas de temps jusqu'à t = 8 s, soit environ 5 minutes sur la modeste machine de l'exercice. Seul le calcul de la vorticité, qui mesure la rotation locale du fluide, a été ajouté après coup pour produire cette image (<code>scripts/make_wake_snapshot.py</code>).</figcaption>
</figure>

<div class="encadre" markdown="1">

**En bref**

- **L'exercice.** Un superviseur humain a confié à un ensemble d'agents d'intelligence artificielle, un coordinateur et quinze agents spécialisés, la construction complète d'un logiciel scientifique à partir d'un cahier des charges d'environ 170 lignes.
- **Le résultat.** Environ 20 000 lignes de code, de tests et de documentation : un simulateur d'écoulement de fluide, une bibliothèque de quantification des incertitudes, deux études complètes et une application de bureau à six onglets.
- **La vérification.** Le simulateur reproduit 7 des 8 valeurs d'un cas test de référence reconnu internationalement ; la huitième, la portance maximale, reste 1,9 % sous l'intervalle attendu. L'ensemble est couvert par 64 tests automatisés, tous réussis.
- **Le temps.** 2 h 32 min de bout en bout, pauses de validation humaine comprises. À titre de comparaison, un spécialiste travaillant seul aurait besoin de plusieurs semaines à plusieurs mois (estimation discutée à la section 9).
- **Le rôle de l'humain.** Il n'a écrit aucune ligne de code. Il a formulé la consigne, donné son feu vert à chaque étape, surveillé la consommation de ressources et réorienté le travail quand il le fallait.
- **La leçon principale.** La qualité de la préparation (des objectifs vérifiables, des pièges signalés d'avance, des frontières nettes entre modules) a davantage pesé que la puissance des modèles.

</div>

## Comment lire ce document

Ce document s'adresse à des lecteurs de formation scientifique **qui ne sont pas forcément spécialistes** de mécanique des fluides, de statistique ou de développement logiciel. Chaque notion technique est expliquée à sa première apparition, et un **glossaire** figure en annexe A.

- Les **sections 1 à 3** posent le décor : ce qu'est un « agent » d'IA, le problème physique traité et ce que recouvre la quantification des incertitudes.
- Les **sections 4 à 7** décrivent ce qui a été produit, comment le travail s'est déroulé et pourquoi il a abouti.
- Les **sections 8 et 9** discutent les limites de l'exercice et l'ordre de grandeur du temps gagné.
- La **section 10** propose une mise en perspective, domaine par domaine.

Les chiffres proviennent du journal de construction et des relevés de télémétrie conservés dans le dépôt (voir la section 11). Lorsqu'un chiffre est une **estimation** et non une mesure, le texte le précise.

---

## 1. De quoi parle-t-on ? L'intelligence artificielle « agentique » en quelques mots

### 1.1 Du dialogue à l'action

La plupart des gens connaissent les grands modèles de langage (*LLM*, pour *Large Language Models*) à travers la conversation : on pose une question, le modèle répond par du texte. Si ce texte est du code informatique, c'est à l'utilisateur de le copier, de l'exécuter, de constater qu'il ne fonctionne pas tout à fait, de revenir vers le modèle, et ainsi de suite. Le modèle, lui, ne voit jamais le résultat de ce qu'il a proposé.

On parle d'**agent** lorsque le modèle est placé dans une **boucle de rétroaction** et dispose de véritables outils : il peut lire et écrire des fichiers, lancer des programmes, exécuter des tests, lire les messages d'erreur, puis corriger son propre travail. Il ne se contente plus de supposer que son code fonctionne : il l'exécute et observe le résultat. Dans cet exercice, les agents ont ainsi contrôlé par eux-mêmes, avant d'enregistrer leur travail, des ordres de convergence numérique, des valeurs de référence publiées, le respect des règles de style du code et les temps de calcul.

<figure>
<img src="figures/fr_agent_et_essaim.png" alt="Boucle d'un agent et organisation en essaim">
<figcaption><b>Figure 1.</b> À gauche, le principe d'un agent : un cycle « réfléchir, agir, observer, corriger », répété jusqu'à ce que des critères objectifs soient satisfaits. À droite, l'organisation retenue ici : un coordinateur, lui-même une IA, distribue le travail à des agents spécialisés qui opèrent sur une machine distante, sous le contrôle d'un superviseur humain qui autorise chaque étape.</figcaption>
</figure>

### 1.2 Un essaim plutôt qu'un agent unique

Un projet qui mêle physique, mathématiques appliquées, statistique et interface graphique ne tient pas dans une seule conversation : le contexte deviendrait trop volumineux et trop hétérogène. L'exercice a donc adopté une organisation en **essaim** (*swarm*), comparable à un chantier où un chef de chantier coordonne plusieurs corps de métier.

- **Un coordinateur** (modèle `gemini-4-neon-medium`). Il lit le cahier des charges, prépare l'environnement de travail et fixe les **conventions d'interface** entre modules, c'est-à-dire la manière exacte dont les pièces devront s'emboîter. Il découpe ensuite le chantier en **vagues** de lots de travail indépendants, surveille les agents et les ressources de la machine, assemble et vérifie l'ensemble, tient le journal de bord, envoie les résultats sur le dépôt de code et s'arrête à chaque étape pour obtenir l'accord du superviseur.
- **Quinze agents spécialisés, éphémères** (modèle `gemini-4-hydrogen-medium`), dont deux ou trois travaillent en parallèle au sein d'une même vague. Chacun reçoit une consigne ciblée et la **propriété exclusive d'un ensemble de fichiers**, de sorte que deux agents ne modifient jamais le même fichier en même temps. Il écrit le code et ses tests, vérifie lui-même les critères d'acceptation, rend compte au coordinateur de ses temps et de ses résultats, puis il est arrêté une fois la vague validée.

Ce découpage a eu une conséquence pratique notable : sur l'ensemble des six vagues, **aucun conflit de fusion** (*merge conflict*) n'est survenu, c'est-à-dire aucune situation où deux contributions contradictoires doivent être réconciliées à la main.

### 1.3 Une machine distante, un humain aux commandes

Tout le travail s'est déroulé sur une **machine virtuelle distante**, louée dans le cloud et isolée de tout autre système : Linux Ubuntu 24.04, **2 processeurs virtuels** (vCPU), 7,8 Go de mémoire. Le développement, les calculs d'écoulement, les campagnes statistiques, les tests de l'interface graphique et l'envoi des modifications sur le dépôt Git (*push*) y ont tous été exécutés. Le superviseur suivait l'avancement à distance, en dialoguant avec le coordinateur. La machine est modeste : un ordinateur portable récent est plus puissant.

Le superviseur a gardé la maîtrise du processus à trois niveaux.

1. **Relecture avant lancement.** Le coordinateur a d'abord reformulé la consigne (périmètre, branche de travail isolée, modèles utilisés) et n'a démarré qu'après le feu vert explicite du superviseur.
2. **Points de contrôle à chaque vague.** Six jalons, notés G1 à G6, ont chacun donné lieu à un compte rendu chiffré (durées, temps de calcul, volume produit, résultats des tests) avant l'autorisation de passer à la suite.
3. **Maîtrise de la consommation.** Tout changement de modèle ou d'« effort de raisonnement » des agents était soumis à son accord. Faute de raison d'en changer, il a conservé le réglage initial du début à la fin.

Le superviseur n'a pas été un simple spectateur : il est intervenu à plusieurs reprises, et ces interventions ont compté.

- En vague 2, un agent avait terminé son travail **sans le signaler**. Le superviseur a demandé au coordinateur d'aller vérifier directement sur la machine plutôt que de se fier au tableau de suivi. Le coordinateur a constaté que le travail était bien fait, a lancé les tests, qui passaient, et a corrigé trois avertissements de style.
- En vague 4, le superviseur, inquiet d'un calcul qui semblait bloqué, a demandé de vérifier l'occupation des processeurs. Le calcul n'était pas bloqué, simplement long. En revanche, la vérification a révélé **deux processus orphelins**, restes d'un lancement précédent, qui accaparaient environ 83 % de la puissance disponible. Une fois ces processus arrêtés, le calcul a pu disposer de toute la machine.
- Le superviseur a aussi **arbitré le périmètre** : il n'a retenu qu'une partie des extensions facultatives en vague 5 (l'approche « multifidélité » a été écartée) et il a ajouté une interface graphique en vague 6.

### 1.4 Tokens, quotas et coût

Les modèles de langage lisent et écrivent du texte découpé en **tokens** (en français, « jetons »), des fragments de trois à quatre caractères environ. Leur usage est facturé, ou décompté d'un quota, au nombre de tokens lus et écrits. À chaque étape, un agent relit tout ou partie de l'historique de son travail, si bien que le volume lu dépasse de loin le volume réellement produit. Le superviseur avait donc demandé **un suivi régulier de la consommation**, afin de pouvoir freiner si nécessaire. Les compteurs exacts ne sont pas accessibles depuis la machine de travail ; la section 9 en donne une estimation raisonnée.

---

## 2. Le problème physique : un cylindre dans un canal

### 2.1 Le cas test

Le support physique de l'exercice est un **cas test de référence** classique de la mécanique des fluides numérique, dit « DFG » parce qu'il a été défini dans le cadre d'un programme de recherche de la *Deutsche Forschungsgemeinschaft*, l'agence allemande de financement de la recherche (Schäfer et Turek, 1996). Un fluide visqueux s'écoule dans un canal plan de 2,2 m de long et 0,41 m de haut, et contourne un cylindre de 10 cm de diamètre, légèrement décentré. Plusieurs équipes de recherche ont calculé ce cas avec des codes indépendants, et la synthèse de leurs résultats a fourni des **intervalles de référence** pour quelques grandeurs caractéristiques :

- la **traînée**, l'effort exercé sur le cylindre dans le sens de l'écoulement ;
- la **portance**, l'effort transversal, vers le haut ou vers le bas ;
- la **différence de pression** entre le point avant et le point arrière du cylindre ;
- la **longueur de recirculation**, c'est-à-dire l'étendue de la zone, derrière l'obstacle, où le fluide tourne sur lui-même ;
- pour le cas oscillant, la **fréquence de détachement des tourbillons**, exprimée sans dimension par le nombre de Strouhal.

Un nouveau simulateur dont les résultats tombent dans ces intervalles apporte une preuve indépendante et objective de sa justesse. C'est ce qui rend ce cas précieux : **la vérification ne repose pas sur la parole de celui qui a écrit le code**.

### 2.2 Deux régimes

Le comportement de l'écoulement est gouverné par un seul nombre sans dimension, le **nombre de Reynolds** (Re). Il compare l'inertie du fluide, qui tend à le faire continuer tout droit, à sa viscosité, qui tend à amortir les mouvements. Un Reynolds faible correspond à un écoulement lent et « sirupeux », un Reynolds élevé à un écoulement vif, propice aux instabilités.

- **Cas 2D-1, Re = 20 : régime stationnaire.** L'écoulement est calme et ne varie pas dans le temps. Deux petits tourbillons, presque symétriques, restent accrochés derrière le cylindre. Sur le maillage le plus fin, **les quatre grandeurs de référence tombent dans les intervalles publiés** (traînée 5,580 ; portance 0,0106 ; longueur de recirculation 0,0846 ; différence de pression 0,1173).
- **Cas 2D-2, Re = 100 : régime périodique.** Le sillage oscille et libère des tourbillons alternés, comme sur l'image d'ouverture. **Trois des quatre grandeurs** tombent dans les intervalles. La portance maximale (0,971) reste 1,9 % sous la borne basse (0,99), ce qui tient vraisemblablement à une résolution insuffisante du maillage dans le sillage proche (voir la section 8).

Entre ces deux régimes, l'écoulement stationnaire perd sa stabilité à une valeur précise du nombre de Reynolds, dite **critique** : une petite perturbation, au lieu de s'amortir, se met alors à croître jusqu'à une oscillation entretenue. Les mathématiciens parlent de **bifurcation de Hopf**. Un module d'analyse de stabilité, écrit en vague 5, situe ce seuil à **Re<sub>c</sub> = 51,2** sur le maillage utilisé pour les campagnes, en accord avec les simulations directes, qui encadrent la transition entre 45 et 55.

### 2.3 Pourquoi ce cas est un bon terrain d'essai pour les incertitudes

Au-delà de la simulation elle-même, ce cas réunit trois **pièges** bien connus, sur lesquels butent les approches naïves de quantification des incertitudes. Le cahier des charges les signalait explicitement.

1. **Le piège de la phase.** En régime oscillant, une « photo » de l'écoulement à un instant donné dépend de la position du sillage dans son cycle. Deux simulations aux paramètres presque identiques peuvent donc donner des images instantanées très différentes, simplement parce qu'elles sont décalées dans le temps. Un modèle statistique entraîné sur de telles images s'en trouve brouillé. La parade consiste à travailler sur des grandeurs **indépendantes de la phase** : moyenne temporelle, intensité des fluctuations, amplitude de l'oscillation principale.
2. **Le piège de la bifurcation.** De part et d'autre du seuil critique, la physique change de nature. Un modèle statistique « lisse » qui enjamberait ce seuil serait faux des deux côtés. Chacune des deux études a donc été délibérément cantonnée d'un seul côté du seuil.
3. **Le piège du maillage.** Pour comparer les champs calculés lorsqu'on modifie la géométrie (en déplaçant ou en rétrécissant le cylindre, par exemple), il faut que le **maillage**, c'est-à-dire le découpage du domaine en petits triangles sur lesquels porte le calcul, garde la même structure d'une simulation à l'autre. Un mailleur qui produirait un découpage entièrement nouveau à chaque modification rendrait les champs incomparables point à point. Le mailleur écrit pendant l'exercice déforme le maillage sans en changer la structure, et un test le vérifie sur 108 configurations extrêmes.

---

## 3. La quantification des incertitudes en quelques mots

Une simulation numérique ne vaut que ce que valent ses données d'entrée. Or celles-ci sont rarement connues exactement : la vitesse d'entrée du fluide n'est mesurée qu'à quelques pour cent près, la viscosité dépend de la température, l'obstacle n'est jamais exactement à sa position nominale. La **quantification des incertitudes** (*UQ*, pour *Uncertainty Quantification*) s'attache à des questions comme celles-ci.

- **Propagation.** Si les entrées sont incertaines, quelle est l'incertitude sur les résultats ? Dans quelle fourchette, par exemple, la traînée a-t-elle de bonnes chances de se trouver ?
- **Sensibilité.** Parmi toutes les entrées incertaines, lesquelles pèsent vraiment sur le résultat, et lesquelles peut-on négliger ? Les **indices de Sobol** répartissent la variance du résultat entre les différentes entrées.
- **Calage** (ou **calibration**), un problème inverse. Que peut-on dire, à partir de mesures, des paramètres mal connus, et avec quelle confiance ? Les méthodes bayésiennes, en particulier les méthodes de Monte-Carlo par chaînes de Markov (*MCMC*), fournissent non pas une valeur unique, mais une loi de probabilité sur les paramètres compatibles avec les mesures : la **loi a posteriori**.
- **Optimisation sous incertitude.** Comment choisir une conception qui reste bonne même dans les situations défavorables, et pas seulement dans le cas nominal ?

Toutes ces questions exigent de faire tourner le simulateur **des centaines, voire des milliers de fois**. Lorsque chaque simulation coûte une minute ou plus, ce nombre devient vite prohibitif. On construit alors un **métamodèle** (ou modèle de substitution) : une approximation statistique, apprise sur quelques dizaines de simulations, qui prédit le résultat presque instantanément et, pour certaines familles comme le krigeage, estime aussi sa propre erreur. Ce projet en propose plusieurs familles : le krigeage (processus gaussiens), le chaos polynomial, et la réduction de champs complets par décomposition orthogonale aux valeurs propres (*POD*).

La qualité d'un métamodèle se mesure par validation croisée, à l'aide d'un coefficient noté Q² : il vaut 1 pour une prédiction parfaite et 0 pour une prédiction qui ne fait pas mieux que la simple moyenne des données.

**Deux résultats concrets, et intuitifs, de l'étude stationnaire.**

- La **traînée** dépend surtout de la vitesse d'entrée (67 % de sa variance) et de la viscosité (31 %). La position du cylindre n'y joue pratiquement aucun rôle.
- La **portance**, au contraire, est gouvernée par la **position verticale du cylindre** : un cylindre décentré dans le canal est « aspiré » vers l'une des parois. Cette position explique à elle seule près de la moitié de la variance de la portance, et 86 % si l'on compte ses interactions avec les autres paramètres.

**Le « crime inverse ».** Pour tester une méthode de calage, on fabrique de fausses mesures avec le simulateur, puis on vérifie que la méthode retrouve les paramètres qui ont servi à les produire. Si ces mesures sont fabriquées avec *exactement le même* simulateur que celui qui sert au calage, le test est trop facile, donc trompeur : c'est ce qu'on appelle le **crime inverse**. Ici, les fausses mesures ont été produites sur un maillage plus fin que celui du calage, ce qui reproduit, en miniature, l'écart inévitable entre un modèle et la réalité. Dans l'étude stationnaire, les intervalles de crédibilité à 95 % issus du calage contiennent la vraie valeur dans **94,4 %** des cas, un taux très proche du taux attendu.

<figure>
<img src="../figures/unsteady_phase_comparison.png" alt="Champs indépendants de la phase et cliché instantané">
<figcaption><b>Figure 2.</b> Le piège de la phase, mis en évidence par l'étude instationnaire. Les trois cartes montrent des grandeurs indépendantes de la phase : vitesse moyenne, intensité des fluctuations et amplitude de l'oscillation principale. Le diagramme en bas à droite compare la qualité des métamodèles (Q², 1 = parfait). Elle atteint environ 0,98 ou plus pour les grandeurs indépendantes de la phase, contre 0,923 pour la photo instantanée (barre rouge), dont l'erreur est 5,4 fois plus grande. <i>Figure produite telle quelle par un agent, avec ses légendes d'origine en anglais.</i></figcaption>
</figure>

---

## 4. Ce qui a été livré

### 4.1 Quatre briques bien séparées

<figure>
<img src="figures/fr_architecture.png" alt="Architecture en quatre briques">
<figcaption><b>Figure 3.</b> Les quatre briques livrées. Le simulateur ① et la boîte à outils statistique ② s'ignorent totalement. La passerelle ③ est le seul endroit où ils se rencontrent, et l'atelier graphique ④ s'appuie sur l'ensemble.</figcaption>
</figure>

| Brique | En termes simples | En termes techniques | S'appuie sur |
|---|---|---|---|
| **① Simulateur** (`ufe`) | Découpe le canal en triangles, calcule l'écoulement, stationnaire ou oscillant, et en déduit les efforts sur l'obstacle. | Mailleur structuré multibloc, avec une couronne de mailles en O autour du cylindre ; éléments finis de Taylor-Hood P2/P1 isoparamétriques, qui épousent exactement le bord courbe ; solveur stationnaire (itérations de Picard, puis Newton) ; schéma en temps BDF2-AB2 ; dérivées exactes par rapport aux paramètres, par différentiation implicite ; analyse de stabilité linéaire (ARPACK) ; efforts calculés à partir du résidu de la formulation faible. | `numpy`, `scipy`, `numba` |
| **② Boîte à outils incertitudes** (`uqkit`) | Prépare les campagnes de calcul, apprend des métamodèles, mesure les sensibilités, cale les paramètres sur des mesures, cherche des conceptions robustes. Elle ne sait rien des fluides et peut servir avec n'importe quel simulateur. | Plans d'expériences (Monte-Carlo, hypercube latin, suites de Sobol, plans de Saltelli et de Morris) ; POD pondérée par la matrice de masse ; krigeage anisotrope ; chaos polynomial ; indices de Sobol avec intervalles de confiance par *bootstrap* ; calage par approximation de Laplace et par MCMC ; optimisation robuste (CVaR, approximation par moyenne d'échantillon, optimisation bayésienne). | `numpy`, `scipy` |
| **③ Passerelle** (`uqfe_adapter`) | Présente le simulateur à la boîte à outils sous une forme simple : « des paramètres en entrée, des résultats en sortie ». | Seul module qui importe à la fois ① et ② ; modèles sérialisables, exécutables en parallèle dans plusieurs processus. | ①, ② |
| **④ Atelier graphique** (`uqfe_gui`) | Application de bureau pour tout faire à la souris : définir un cas, voir l'écoulement évoluer, lancer une campagne, explorer les résultats. | Interface Qt 6 (PySide6) à six onglets ; thèmes clair et sombre ; sauvegarde et rechargement des simulations ; script d'empaquetage pour Linux et macOS. | PySide6 (optionnel), `matplotlib` |

**Une règle volontairement contraignante : tout est fait maison.** Le cahier des charges interdisait d'utiliser, dans le code livré, les grandes bibliothèques existantes de simulation par éléments finis (FEniCS, par exemple), de maillage (gmsh) et de statistique (PyMC, SALib, scikit-learn). Seules les briques mathématiques de base étaient autorisées : calcul matriciel, algèbre linéaire creuse, tracé de graphiques. Ce n'est pas une recommandation pour un projet réel, où l'on réutiliserait au contraire ces outils éprouvés : **c'est une règle d'exercice**, destinée à mesurer l'étendue de ce que les agents savent construire par eux-mêmes. Un test automatique inspecte le code source à chaque exécution de la suite de tests, et échoue si une bibliothèque interdite apparaît ou si le simulateur et la boîte à outils se mettent à dépendre l'un de l'autre.

### 4.2 Le produit final : l'atelier graphique

L'atelier graphique rassemble toute la chaîne dans une seule application de bureau. On y décrit un cas (vitesse, viscosité, forme et position de l'obstacle, finesse du maillage), on lance le calcul, puis on explore les résultats. Les six onglets suivent l'ordre naturel d'une étude : définir un cas, visualiser l'écoulement, préparer et lancer une campagne de simulations, construire les métamodèles et mesurer les sensibilités, caler les paramètres sur des mesures et, pour finir, optimiser sous incertitude.

<figure>
<img src="figures/fr_atelier_graphique.png" alt="Capture de l'atelier graphique UQ-FE">
<figcaption><b>Figure 4.</b> L'atelier graphique en cours d'utilisation, onglet de visualisation de l'écoulement. Le cas simulé est le cas DFG 2D-2 (Re = 100) : 8 secondes d'écoulement, calculées en 28 secondes sur les 2 processeurs de la machine. En haut, le choix de la grandeur affichée, ici la vorticité (la rotation locale du fluide), et de sa plage de couleurs. Juste en dessous, un curseur permet de faire défiler les instantanés ou de les animer : on voit les tourbillons se détacher, puis partir vers l'aval. Au centre, l'allée de tourbillons à l'instant t = 7,56 s. En bas, l'évolution dans le temps de la traînée, de la portance et de la différence de pression : le trait rouge pointillé marque l'instant affiché, et l'on voit l'oscillation de la portance s'installer progressivement entre 1 et 3 s. L'interface est en anglais. <i>La vorticité et sa lecture animée ont été ajoutées après l'exercice, sur le même code.</i></figcaption>
</figure>

### 4.3 Quelques chiffres

| Élément | Valeur |
|---|---|
| Volume livré | ≈ 20 000 lignes (code, tests et documents), ≈ 760 Ko de texte, 11 figures d'étude |
| Tests automatisés | 58 tests rapides (physique et statistique, exécutés en ≈ 81 s) et 6 tests de l'interface graphique, tous réussis |
| Vérification numérique | Ordres de convergence théoriques retrouvés sur solutions manufacturées ; cas DFG 2D-1 : 4 grandeurs sur 4 ; cas DFG 2D-2 : 3 sur 4 |
| Étude stationnaire | 4 paramètres incertains, 80 simulations, métamodèles avec Q² ≥ 0,99, calage vérifié sur 12 simulations de référence sur maillage fin |
| Étude instationnaire | 3 paramètres incertains, 28 simulations périodiques, Q² ≥ 0,98 sur les grandeurs indépendantes de la phase |
| Documentation | Conception, vérification, deux rapports d'étude, guide de l'interface, journal de bord, télémétrie |

---

## 5. Le déroulé, vague par vague

En **2 h 32 min** de temps écoulé, pauses de validation humaine comprises, un coordinateur a piloté **quinze agents** répartis sur **six vagues**, précédées d'une phase d'installation (vague 0) et suivies d'une courte phase de finition de l'interface.

<figure>
<img src="figures/fr_chronologie_vagues.png" alt="Chronologie par vague">
<figcaption><b>Figure 5.</b> À gauche, vague par vague, la durée d'activité cumulée des agents (en bleu) et le temps de calcul consommé par la machine (en orange). À droite, le nombre de lignes ajoutées et le nombre d'agents mobilisés. La vague 4 se distingue : elle est dominée par les simulations d'écoulement, et non par l'écriture de code.</figcaption>
</figure>

| Vague | Contenu | Agents | Durée agents | Temps de calcul | Résultat au point de contrôle |
|---|---|---:|---:|---:|---|
| **V0** | Environnement, squelette des modules, tests d'isolation, télémétrie | 0 | — | 0 | Socle en place sur le dépôt |
| **V1** | Mailleur, éléments finis et leur vérification, socle statistique | 3 | 9 min | 3 s | 22 tests réussis ; ordres de convergence théoriques retrouvés |
| **V2** | Solveurs stationnaire et instationnaire, cas DFG, sensibilité et calage | 3 | 16,5 min | 13,5 min | 36 tests ; DFG 2D-1 : 4/4 ; 2D-2 : 3/4 ; cas tests statistiques retrouvés exactement |
| **V3** | Géométrie paramétrée, passerelle, étude stationnaire complète | 2 | 11,8 min | 3,4 min | 46 tests ; 80 simulations et 12 références fines ; couverture du calage : 94,4 % |
| **V4** | Étude instationnaire complète, documents de conception et de vérification | 2 | 70 min | 83 min | 28 simulations et 4 références fines ; Q² ≥ 0,98, contre 0,923 pour la photo instantanée |
| **V5** | Extensions : optimisation robuste, dérivées exactes, seuil de stabilité | 2 | 6,8 min | 1,7 min | 58 tests en 81 s ; écart aux différences finies inférieur à 10<sup>−5</sup> ; Re<sub>c</sub> = 51,2 |
| **V6** | Atelier graphique à six onglets, thèmes, sauvegarde, empaquetage | 3 | 7,8 min | 0,8 min | 6 tests d'interface sur 6 ; les six onglets vérifiés |
| **Total** | **Chaîne complète, documentation et figures** | **15** | **≈ 117 min** | **≈ 102 min** | **≈ 20 000 lignes** |

**Trois observations.**

1. **Les agents chargés d'écrire du code sont rapides et réguliers.** Les quatorze agents dont c'était la tâche ont tous terminé en **2 à 8 minutes**, sans relance ni changement de modèle.
2. **Ce qui prend du temps, c'est la physique.** Près de **80 % du temps de calcul** de la machine a été absorbé par les simulations instationnaires de la vague 4 : une trentaine d'écoulements oscillants, chacun calculé sur des milliers de pas de temps. Pendant ces longs calculs, l'agent concerné attendait **sans consommer de tokens**. Le facteur limitant n'était donc pas l'IA, mais la puissance de la machine (2 processeurs).
3. **Le calcul parallèle demande de la rigueur, même sur une petite machine.** Les bibliothèques de calcul matriciel lancent par défaut plusieurs fils d'exécution (*threads*). Avec deux simulations lancées en parallèle, elles se disputaient les deux processeurs. Limiter chaque simulation à un seul fil a fait passer l'accélération obtenue avec deux processus de 1,01 à 1,26. L'arrêt des deux processus orphelins évoqués à la section 1.3 a rendu à la campagne en cours environ 83 % de la puissance de calcul.

**Ce qui a permis d'éviter les conflits.** Chaque agent possédait ses propres fichiers, et les conventions d'interface communes avaient été fixées **avant** le lancement de chaque vague : la structure de données du maillage (ordre des nœuds) en vague 1, l'état partagé de l'application graphique en vague 6. L'intégration a ainsi fonctionné du premier coup à chaque vague.

---

## 6. La consigne de départ et le cahier des charges

### 6.1 La consigne du superviseur (traduction)

> « J'aimerais que tu essaies de superviser l'exercice de construction suivant. Je joins un cahier des charges sommaire de ce qu'il faut construire. Je voudrais que tu orchestres la construction en t'appuyant sur un essaim de sous-agents que tu surveilleras (commence avec des agents *Hydrogen* en effort moyen, et nous verrons plus tard s'il faut ajuster, avec mon autorisation, à un point de contrôle). En plus de ce que décrit le cahier des charges, je veux deux choses : que tu enregistres, et que les agents te communiquent, les horodatages et l'effort en tokens et en calcul tout au long du processus de construction ; ET que tu vérifies régulièrement la consommation de quota et m'en rendes compte, pour que je puisse m'assurer qu'elle ne dérape pas (je pourrai être amené à te demander d'ajuster en conséquence l'effort des sous-agents). J'ai créé pour toi une branche de travail (`uqfe-autom`) ; tu as toute autonomie dessus, tu peux y pousser tes modifications sans restriction, sans consulter ni modifier les autres branches. Commence par me reformuler la consigne, et je te donnerai le feu vert. »

Le texte original, en anglais, figure en annexe B.

### 6.2 Le cahier des charges en résumé

Le cahier des charges joint, d'environ 170 lignes, **ne prescrivait délibérément pas les algorithmes internes** : « l'architecture, les algorithmes et l'organisation du travail sont laissés au choix de qui réalise le projet ». Il fixait en revanche des **contraintes strictes et vérifiables**.

- **Objectif.** Deux bibliothèques maison, l'une de simulation, l'autre d'incertitudes, reliées par une passerelle minimale et aboutissant à deux études complètes de quantification des incertitudes sur le cas du cylindre.
- **Règles du jeu.** Aucun emprunt aux grandes bibliothèques du domaine ; indépendance stricte entre les deux bibliothèques ; budget de calcul d'un seul poste de travail ; reproductibilité, chaque calcul étant identifié par une empreinte de sa configuration ; statuts d'échec explicites (« les échecs sont des données ») ; suite de tests rapide, de moins de 2 minutes ; aucun avertissement de l'analyseur de code `ruff`.
- **Physique imposée.** Géométrie exacte, conditions aux limites, définitions des grandeurs d'intérêt et intervalles de référence publiés.
- **Capacités obligatoires et facultatives**, assorties de **critères d'acceptation** chiffrés : ordres de convergence sur solutions manufacturées, ordre optimal retrouvé en présence de bords courbes, solutions analytiques de Kovasznay et de Taylor-Green, indices de Sobol de la fonction d'Ishigami, loi a posteriori exacte d'un cas gaussien conjugué, calage sans crime inverse.
- **Pièges connus** (phase, bifurcation, structure du maillage, instabilité numérique liée au pas de temps, budget de précision), **neuf questions ouvertes** de conception, **livrables attendus** et **points de contrôle suggérés**.

### 6.3 Pourquoi la qualité de la préparation a été déterminante

Un échec classique de la programmation autonome par IA consiste à donner une consigne vague, du type « construis-moi un simulateur de fluides et une bibliothèque statistique », et à espérer que tout se passe bien. Si cette construction à quinze agents a abouti proprement, du premier coup, à chacune des six vagues, c'est en grande partie grâce au soin apporté à la consigne et à l'organisation.

1. **Des objectifs mesurables plutôt que des instructions détaillées.** Des **invariants mathématiques vérifiables** (ordres de convergence attendus, intervalles publiés, solutions exactes connues) ont donné aux agents des **juges objectifs** pour contrôler eux-mêmes leur travail, tout en leur laissant le choix d'algorithmes efficaces et adaptés.
2. **Des pièges signalés d'avance.** Nommer dès le départ les pièges de la phase, de la bifurcation et du maillage a évité de perdre des vagues entières sur des solutions naïves vouées à l'échec.
3. **Des frontières traduites en tests.** Dès la vague 0, la règle « pas de dépendance croisée, pas de bibliothèque interdite » a pris la forme d'un test automatique : aucun des quinze agents ne pouvait l'enfreindre sans faire échouer la suite de tests.
4. **Des lots indépendants et des interfaces fixées d'avance.** C'est ce qui a permis à deux ou trois agents de travailler en parallèle sans se gêner.
5. **Des étapes validées et une surveillance des ressources.** Chaque pause a permis au superviseur de contrôler les résultats numériques et la consommation, de corriger l'usage de la machine et d'ajuster le périmètre.

---

## 7. L'étendue des compétences mobilisées

Un tel projet mobiliserait d'ordinaire plusieurs profils : un spécialiste de mécanique des fluides numérique, un numéricien, un statisticien spécialiste des incertitudes et un développeur d'applications. L'exercice a couvert tous ces domaines en parallèle.

<figure>
<img src="figures/fr_volume_par_domaine.png" alt="Volume de code par domaine">
<figcaption><b>Figure 6.</b> Répartition approximative du code et des tests livrés, par grand domaine. L'interface graphique, la discipline la moins « scientifique », est la plus volumineuse, ce qui est fréquent en pratique.</figcaption>
</figure>

| Domaine | Ce qui a été couvert | Comment on sait que c'est juste |
|---|---|---|
| **Mécanique des fluides** | Écoulement incompressible en canal, zone de recirculation, bifurcation vers l'allée de tourbillons, similitude de Reynolds, calcul des efforts. | Intervalles DFG : 4 sur 4 en stationnaire, 3 sur 4 en périodique. Deux écoulements de même Reynolds donnent des coefficients identiques à 3,6 × 10<sup>−15</sup> près. |
| **Maillage et discrétisation** | Mailleur maison dont la structure est préservée lors des déformations ; bords courbes représentés exactement ; contrôle de la qualité des triangles sur 108 configurations extrêmes. | Structure strictement identique sous déformation. Avec des bords courbes, l'ordre de convergence optimal est retrouvé (3,02, contre 2,02 avec des bords droits). |
| **Mathématiques numériques et stabilité** | Assemblage par éléments finis, convergence quadratique de Newton, schéma en temps d'ordre 2, dérivées exactes par rapport aux paramètres, problème aux valeurs propres pour la stabilité. | Ordres théoriques retrouvés sur plusieurs cas tests ; dérivées en accord avec les différences finies à 10<sup>−5</sup> près ; Re<sub>c</sub> = 51,2. |
| **Incertitudes : métamodèles et sensibilité** | Plans d'expériences, réduction de champs, krigeage, chaos polynomial, métamodèles de champs complets, cartes de sensibilité point par point. | Fonctions tests de la littérature retrouvées exactement ; indices de Sobol de la fonction d'Ishigami dans leurs intervalles à 95 % ; Q² ≥ 0,99 en stationnaire (au-delà de 0,999 pour la traînée, la différence de pression, la longueur de recirculation et les champs). |
| **Incertitudes : calage et optimisation** | Vraisemblance tenant compte de l'erreur du métamodèle, calage par approximation de Laplace et par MCMC, études sans crime inverse, mesures de risque (VaR, CVaR), optimisation bayésienne. | Loi a posteriori exacte retrouvée sur un cas analytique ; couverture de 94,4 % en stationnaire ; convergence sur des fonctions tests classiques. |
| **Génie logiciel et orchestration** | Découpage en vagues, exécution distante, gestion des dépendances, isolation vérifiée, campagnes parallèles capables de reprendre après une interruption, 64 tests, interface graphique. | Tous les tests réussis ; aucun avertissement de l'analyseur de code ; journal chronologique et télémétrie complets dans le dépôt. |

---

## 8. Limites et points de vigilance

Un retour d'expérience honnête doit dire ce qui n'a pas été atteint, et ce qui n'a pas été vérifié.

**Limites relevées pendant l'exercice**

- **Portance maximale du cas oscillant.** Elle reste 1,9 % sous l'intervalle de référence. Un niveau de maillage plus fin est déjà programmé et prêt à l'emploi, mais son coût dépassait ce que permettait la petite machine dans le temps imparti.
- **Atelier graphique.** Il est fonctionnel et testé, mais n'a pas encore été éprouvé par un usage réel prolongé : son ergonomie reste à affiner.
- **Tokens non mesurés.** Les compteurs exacts de la plateforme ne sont pas accessibles depuis la machine de travail. Les chiffres de la section 9 sont des estimations.

**Points de vigilance ajoutés pour cette version française**

- **Les agents ont écrit leurs propres tests.** Ils risquent donc d'être juges et parties. Ce risque est fortement atténué par le recours à des références **extérieures** (intervalles publiés, solutions analytiques exactes, fonctions tests de la littérature), que les agents ne pouvaient pas ajuster à leur convenance. Il ne disparaît pas pour autant, en particulier pour l'interface graphique, qui ne dispose pas de tels juges.
- **Aucune relecture humaine approfondie du code n'a encore eu lieu.** Le superviseur a contrôlé les résultats aux points de contrôle, pas chaque ligne. Une revue par des spécialistes de chaque domaine serait indispensable avant tout usage sérieux.
- **Un calage instationnaire vérifié sur un petit échantillon.** Dans l'étude instationnaire, le calage n'a pu être confronté qu'à 4 références fines. Les taux de couverture obtenus (75 % et 83 %) sont donc très imprécis.
- **Le temps de préparation n'est pas compté.** Les 2 h 32 min n'incluent pas la rédaction du cahier des charges, qui condense une expertise considérable (voir la section 6.3).
- **Le processus lui-même n'est pas strictement reproductible.** Le code produit l'est, mais relancer l'exercice produirait un code différent, peut-être de qualité différente. Une seule exécution ne permet pas de mesurer cette variabilité.
- **Le « tout fait maison » est une règle d'exercice.** Dans un projet réel, on réutiliserait des bibliothèques éprouvées, et le travail des agents changerait de nature (voir la section 10).

---

## 9. Charge de travail et « compression » du temps

À la fin de la construction, le superviseur a demandé au coordinateur deux estimations franches, en acceptant d'emblée leur caractère approximatif.

### 9.1 La question du superviseur (traduction)

> « Dernière chose. Deux estimations grossières. Quelle serait ton estimation de la consommation totale de tokens (coordinateur et agents), en entrée et en sortie, même au doigt mouillé ? Combien de temps faudrait-il, à ton avis, à un professionnel aguerri pour construire quelque chose de cette ampleur et de cette diversité (professionnel du développement, ou de la statistique, ou de la physique, mais pas des trois à la fois, à moins que ce soit possible ?), là encore au doigt mouillé ? Et à un jeune doctorant ? Donne ta meilleure estimation, même si elle est forcément imprécise. »

### 9.2 Estimation de la consommation de tokens

Les estimations ci-dessous sont celles du coordinateur. Elles s'appuient sur des quantités mesurées : environ 400 appels d'outils et ≈ 760 Ko de texte écrit sur disque. Elles comptent un agent de plus que le reste du document, seize au lieu de quinze : le seizième est l'agent chargé, après la construction, de rédiger le document théorique d'accompagnement.

| Poste | Fourchette | Meilleure estimation | Raisonnement |
|---|---:|---:|---|
| **Tokens produits** (code, documents, raisonnement, appels d'outils) | 500 000 – 900 000 | **≈ 700 000** | Le texte présent sur disque représente un plancher d'environ 190 000 tokens, multiplié par 3 à 4 pour tenir compte du raisonnement intermédiaire, des messages et des réécritures. |
| **Tokens lus, au total** (toutes étapes cumulées) | 6 – 12 millions | **≈ 8,5 millions** | Seize agents d'environ 20 à 25 étapes chacun, avec un contexte moyen d'environ 20 000 tokens, plus le coordinateur, dont le contexte grossit au fil d'une soixantaine d'étapes. |
| **Tokens lus, nouveaux** (hors cache) | 1,0 – 1,8 million | **≈ 1,3 million** | En général, 80 à 90 % de ce qu'un agent relit a déjà été lu et se trouve en cache. Des agents éphémères, au contexte court, évitent que ce volume de relecture ne s'emballe. |

Pendant les quelque 80 minutes de calcul intensif de la vague 4, l'agent concerné n'a consommé **aucun token**.

### 9.3 Temps humain équivalent, à périmètre identique

Il s'agit ici de produire, en partant de zéro et sans bibliothèque spécialisée, environ 20 000 lignes de code vérifié couvrant quatre domaines : éléments finis avec bords courbes, mailleur et analyse de stabilité ; métamodèles, sensibilité, calage et optimisation ; deux études d'incertitudes croisant plusieurs niveaux de finesse de maillage ; interface graphique et documentation. Le coordinateur estime le temps nécessaire comme suit.

| Profil (à plein temps, ≈ 40 h par semaine) | Durée calendaire | Effort en heures | Pourquoi |
|---|---:|---:|---|
| **Généraliste exceptionnel**, à l'aise à la fois en éléments finis, en statistique bayésienne et en développement d'interfaces | 6 à 10 semaines | ≈ 250 à 400 h | Connaît tous les algorithmes : il ne lui faut que le temps d'écrire, de déboguer, de tester, de mener les études et de câbler l'interface. |
| **Spécialiste confirmé de l'un des trois domaines** | 3 à 6 mois | ≈ 450 à 900 h | Rapide dans son domaine (2 à 3 semaines), il doit se former aux deux autres et y affronter des difficultés subtiles. |
| **Équipe de trois spécialistes** (fluides, incertitudes, logiciel) | 3 à 5 semaines | ≈ 350 à 600 h cumulées | Travail en parallèle, comme l'essaim, avec les frais habituels de coordination et d'intégration entre personnes. |
| **Jeune doctorant**, solide en mathématiques mais débutant en éléments finis, en logiciel statistique et en interfaces | 6 à 12 mois | ≈ 800 à 1 500 h, voire plus | L'équivalent d'une bonne partie d'une thèse, surtout s'il découvre les pièges (bords courbes, phase, crime inverse) sans en avoir la liste au préalable. |

### 9.4 Comment lire ces chiffres

Le coordinateur en déduit une **« compression » d'un facteur 50 à 100** environ entre le temps humain et la durée de l'exercice. Ce facteur appelle trois précautions de lecture.

- **Il compare des choses différentes.** D'un côté, un après-midi de temps écoulé, avec un superviseur expérimenté mobilisé tout du long. De l'autre, des heures d'effort humain. La préparation du cahier des charges n'est pas comptée.
- **Il vaut pour un type de travail précis** : la construction d'un logiciel scientifique **bien posé**, adossé à une littérature établie, avec un cahier des charges soigné et des critères de vérification objectifs. Rien n'indique qu'il s'étende à la recherche de méthodes nouvelles, à des problèmes mal posés ou à la maintenance d'un logiciel en production.
- **Il ne dit rien de ce que l'humain aurait gagné en chemin.** Un spécialiste ou un doctorant qui construit ce logiciel en acquiert une compréhension profonde, invente parfois des méthodes qui vont au-delà des manuels et assume la responsabilité du code dans la durée. L'essaim, lui, a transformé en un après-midi une consigne précise en un atelier vérifié et interactif.

Le superviseur, praticien expérimenté de la quantification des incertitudes, doté d'une expérience intermédiaire en conception logicielle et d'une solide culture scientifique générale, sans être spécialiste de mécanique des fluides, a jugé ces ordres de grandeur cohérents avec sa propre expérience.

---

## 10. Perspectives : ce que l'exercice suggère, domaine par domaine

*Cette section a été ajoutée pour la version française. Elle relève de l'interprétation, non de la mesure : elle s'appuie sur un seul exercice et doit être lue comme une série d'hypothèses de travail.*

**Pour le génie logiciel.** Le centre de gravité se déplace de l'écriture du code vers trois activités : **spécifier** (écrire des critères d'acceptation vérifiables), **découper** (définir des interfaces stables et des lots indépendants) et **vérifier** (concevoir des tests qui servent de juges indépendants). Ce sont des pratiques anciennes du métier (découpage modulaire, contrats d'interface, intégration continue), mais elles deviennent la condition même du bon fonctionnement de l'automatisation, et non plus une simple « bonne pratique ». Le coût marginal d'une interface graphique, d'un script d'empaquetage ou d'une documentation chute fortement, ce qui modifie l'arbitrage habituel entre « faire soi-même » et « réutiliser l'existant ».

**Pour la simulation numérique et la mécanique des fluides.** Construire un code de recherche dédié, ajusté à une question précise, devient beaucoup moins coûteux. Cela peut encourager des prototypes jetables pour explorer une idée, ou des codes de vérification indépendants qui recalculent un cas par une autre voie. La vérification classique (solutions manufacturées, cas tests de référence, études de convergence) retrouve un rôle central : c'est elle qui permet de faire confiance à un code dont on n'a pas écrit chaque ligne. Le facteur limitant redevient la **puissance de calcul**, comme l'a montré la vague 4.

**Pour les incertitudes et l'ingénierie.** La quantification des incertitudes souffre souvent d'un coût d'entrée élevé : relier un simulateur à des outils statistiques, organiser les campagnes, gérer les échecs de calcul. L'exercice montre que cette « plomberie » peut être produite rapidement, à condition que les pièges propres au domaine soient connus et signalés. Le travail de l'ingénieur spécialiste des incertitudes se recentre alors sur la **formulation du problème** (quelles entrées, quelles lois de probabilité, quelles grandeurs d'intérêt, quels pièges) et sur l'**interprétation critique** des résultats.

**Pour l'usage de l'IA et l'organisation du travail.**

- **L'humain change de rôle sans disparaître.** Il passe de l'exécution à la direction : il fixe l'intention, arbitre aux points de contrôle, repère les anomalies que les agents ne signalent pas (l'agent silencieux, les processus orphelins) et décide du périmètre.
- **Un modèle réglé sur un effort de raisonnement moyen a suffi.** La qualité de l'organisation a compté davantage que la puissance du modèle, ce qui a des conséquences directes sur le coût.
- **La traçabilité est acquise.** Horodatages, journal de bord, télémétrie et historique Git rendent le processus auditable a posteriori, alors qu'un développement mené par des humains est rarement documenté à ce niveau de détail.
- **Le principal risque est l'excès de confiance.** Un code produit vite et dont tous les tests sont au vert inspire confiance, mais il n'est validé que pour ce que ces tests vérifient.

**Pour les équipes scientifiques, en résumé.** Les compétences qui prennent de la valeur sont celles qui précèdent et qui suivent l'écriture du code : savoir **quoi demander**, savoir **comment vérifier** et savoir **juger** un résultat. Une solide expertise du domaine reste indispensable, car c'est elle qui permet d'écrire un cahier des charges où les pièges sont nommés, et de repérer un résultat faux mais plausible.

---

## 11. Pour aller plus loin

Les documents suivants, en anglais, se trouvent dans le dépôt.

| Document | Contenu |
|---|---|
| `README.md` | Présentation du projet, installation, commandes principales |
| `docs/DESIGN.md` | Architecture, choix numériques, réponses aux neuf questions ouvertes du cahier des charges |
| `docs/VERIFICATION.md` | Tableaux de convergence, comparaison aux valeurs de référence DFG, vérification statistique |
| `docs/STUDY_STEADY.md`, `docs/STUDY_UNSTEADY.md` | Rapports complets des deux études d'incertitudes |
| `docs/GUI_GUIDE.md` | Guide de l'atelier graphique |
| `docs/BUILD_LOG.md`, `docs/TELEMETRY_DIGEST.md`, `docs/telemetry.jsonl` | Journal chronologique, synthèse et relevés bruts de télémétrie |
| `docs/THEORY_AND_ARCHITECTURE.pdf` | Compagnon théorique (équations, méthodes, architecture) |
| `docs/CONVERSATION_TRANSCRIPT.html` | Transcription de l'échange entre le superviseur et le coordinateur, avec le tableau de suivi de l'essaim |

---

## Annexe A. Glossaire

| Terme | Définition simple |
|---|---|
| **Agent (IA)** | Modèle de langage placé dans une boucle où il peut agir (lire et écrire des fichiers, lancer des programmes), observer le résultat et se corriger. |
| **Allée de von Kármán** | Suite de tourbillons alternés qui se détachent périodiquement derrière un obstacle. |
| **Bifurcation de Hopf** | Changement qualitatif du comportement d'un système lorsqu'un paramètre franchit un seuil : ici, l'écoulement stationnaire devient instable et laisse place à une oscillation périodique. |
| **Calage (bayésien), ou calibration** | Estimation de paramètres mal connus à partir de mesures, sous la forme d'une loi de probabilité plutôt que d'une valeur unique. |
| **Cas test de référence** | Problème standard, calculé par de nombreuses équipes, dont les résultats publiés servent d'étalon. |
| **Cloud (machine dans le)** | Ordinateur loué à distance chez un fournisseur, auquel on accède par le réseau. |
| **Conflit de fusion** (*merge conflict*) | Situation où deux modifications concurrentes d'un même fichier doivent être réconciliées à la main. |
| **Coordinateur** | Agent chargé de découper le travail, de distribuer les tâches, d'assembler et de vérifier les résultats ; il rend compte au superviseur humain. |
| **Crime inverse** | Erreur méthodologique qui consiste à tester une méthode de calage sur des données fabriquées avec exactement le même modèle, ce qui rend le test trop facile. |
| **Éléments finis** | Méthode de calcul qui découpe le domaine en petits éléments (ici des triangles) et y approche la solution par des polynômes simples. |
| **Essaim** (*swarm*) | Ensemble d'agents qui travaillent en parallèle sous la direction d'un coordinateur. |
| **Indices de Sobol** | Mesures de la part de la variance d'un résultat attribuable à chaque entrée incertaine, seule ou en interaction avec les autres. |
| **Machine virtuelle distante** | Ordinateur virtuel loué dans le cloud, isolé et dédié au travail des agents. |
| **Maillage** | Découpage du domaine de calcul en petits éléments géométriques. |
| **MCMC** | Méthodes de Monte-Carlo par chaînes de Markov : techniques d'échantillonnage qui parcourent les valeurs de paramètres compatibles avec des mesures. |
| **Métamodèle** | Approximation statistique rapide d'un simulateur coûteux, apprise sur un nombre limité de simulations. |
| **Nombre de Reynolds** | Nombre sans dimension qui compare l'inertie d'un fluide à sa viscosité et détermine le régime d'écoulement. |
| **Point de contrôle** | Pause prévue où l'humain examine les résultats et autorise, ou non, la suite. |
| **Q²** | Indicateur de qualité d'un métamodèle, calculé par validation croisée : 1 pour une prédiction parfaite, 0 pour une prédiction qui ne fait pas mieux que la moyenne. |
| **Quantification des incertitudes (UQ)** | Ensemble des méthodes qui évaluent comment les incertitudes sur les entrées d'un modèle se répercutent sur ses résultats. |
| **Solution manufacturée** | Technique de vérification où l'on choisit à l'avance une solution exacte, on en déduit le problème correspondant, puis on vérifie que le code la retrouve avec la précision théorique attendue. |
| **Télémétrie** | Relevé automatique des horodatages, temps de calcul et volumes produits tout au long de la construction. |
| **Token (jeton)** | Unité de texte, de trois à quatre caractères environ, que lit et écrit un modèle de langage, et qui sert de base à la facturation. |
| **Vague** | Étape de la construction pendant laquelle plusieurs agents travaillent en parallèle sur des lots indépendants, avant un point de contrôle. |

## Annexe B. Citations originales (anglais)

**Consigne initiale du superviseur (section 6.1)**

> I'd like you to try and supervize the following build exercise. I attached coarse specifications for what to build. i'd like you to orchestrate the build, using a swarm of sub-agents that you will monitor (use Hydrogen agents on medium, for starters, see if that needs adjustement later, with my permission / gate). As an addition to what is described in the enclosed specification document, I want two things : for you to record, and agents reporting to you, timestamps and token / compute effort all along the building workflow / process, ALSO, regular check from you against quota consumption and report to me, to gate, that usage does not get out of control (I may ask you to adjust sub-agents efforts along the way as a result). I started a working branch for you (uqfe-autom), you have full autonomy on it, you can push to that branch without restrictions, and without looking or alterating other branches. Start by reading back to me the instruction, and I will give you the "go-ahead".

**Question finale du superviseur (section 9.1)**

> last thing. Two rough estimates. What would be your estimate on token use overall (orchestrator + agents), tokens in and tokens out, wild guess if any ? How much time do you think it would take a hardened professionnal to build something of this reach / breadth (professional in dev, or in stats or in physics, not all three at the same time, or could be ?) another wild guess ? How about a young PhD student ? Try to give your best guess, even if it is necessarily imprecise.
