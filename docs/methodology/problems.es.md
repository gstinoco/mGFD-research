# Problemas de prueba (9 EDP)

Cada corrida de la matriz principal de `mGFD-research` ejecuta una de nueve ecuaciones diferenciales parciales canónicas en 2D declaradas en `codes/problems.py`. Todas cuentan con solución analítica cerrada $u_{\text{ex}}$ para medir el error nodal de forma exacta sobre costas irregulares sin depender de una malla de referencia fina.

## Resumen de las nueve EDP

| Nombre | Tipo | Orden temporal | Frontera | `upwind` | Horizonte | Objetivo numérico principal |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| `Poisson` | Elíptica | `0` | Dirichlet | `False` | Estacionaria | Precisión difusiva pura y convergencia `O(h^4)` |
| `Poisson_Neumann` | Elíptica | `0` | Mixta (S: Neu, N: Dir) | `False` | Estacionaria | Eliminación de nodo fantasma en costas curvas e islas |
| `Perturbation` | Elíptica singular | `0` | Dirichlet | `True` | Estacionaria | Péclet extremo ($D=10^{-5}$), upwind separado y UA-AMG |
| `Heat` | Parabólica | `1` | Dirichlet | `False` | $t \in [0, 1]$ | Decaimiento difusivo y precisión temporal `BDF4` automática |
| `Heat_Neumann` | Parabólica | `1` | Mixta (S: Neu, N: Dir) | `False` | $t \in [0, 0.5]$ | Flujo de Neumann variable en el tiempo con `BDF4` y CN |
| `Advection_Diffusion` | Transporte | `1` | Dirichlet | `True` | $t \in [0, 1]$ | Pulso gaussiano móvil con difusión equilibrada y upwind |
| `Advection_Reaction_Diffusion` | Transporte + fuente | `1` | Dirichlet | `True` | $t \in [0, 2]$ | Horizonte largo con término de reacción lineal y fuente |
| `Wave` | Hiperbólica | `2` | Dirichlet | `False` | $t \in [0, 1]$ | Onda estacionaria sin amortiguamiento y filtro resolvente $F_3$ |
| `Wave_Neumann` | Hiperbólica | `2` | Mixta (S: Neu, N: Dir) | `False` | $t \in [0, 0.3]$ | Reflexión en frontera de Neumann con nodo fantasma y filtro $F_3$ |

## Convenciones compartidas en los 20 lagos

Dos reglas se aplican de manera idéntica a todas las geometrías dentro de `codes/problems.py`.

En primer lugar, `mGFD` codifica el operador de segundo orden $L u = A u_{xx} + B u_{xy} + C u_{yy} + D u_x + E u_y + F u$ mediante el vector de 6 elementos `operator = [D, E, 2*A, B, 2*C, F]`, donde el factor 2 en $A$ y $C$ compensa los coeficientes $\Delta x^2/2$ y $\Delta y^2/2$ de la serie de Taylor (ver [Formulación matemática](../methodology.md)).

En segundo lugar, los tres problemas con condiciones mixtas (`Poisson_Neumann`, `Heat_Neumann` y `Wave_Neumann`) particionan la frontera mediante `_mixed_south_north_masks(p)`. Con todos los nodos marcados como borde ($p_{i,2} \ne 0$, tanto costa exterior como islas interiores), el script calcula la mediana vertical $y_{\text{med}} = \operatorname{median}\{y_i : p_{i,2} \ne 0\}$ y asigna:

$$\Gamma_N = \{p_i \in \partial \Omega : y_i < y_{\text{med}}\}, \qquad \Gamma_D = \{p_i \in \partial \Omega : y_i \ge y_{\text{med}}\}.$$

Así cada lago ejerce flujo de Neumann en la mitad sur de su contorno exterior y también sobre las islas que caen en esa mitad. Las normales unitarias exteriores $\hat{n}_i = (n_x, n_y)$ se calculan de forma automática desde las coordenadas con `cloud.estimate_normals()`.

## Problemas elípticos y de perturbación singular (`order = 0`)

### 1. `Poisson`

- Ecuación: $\nabla^2 u = u_{xx} + u_{yy} = f(x, y)$ en $\Omega$.
- Vector de operador: `[0, 0, 2, 0, 2, 0]`, `upwind = False`.
- Solución exacta y término fuente:

$$u_{\text{ex}}(x, y) = 2 e^{2x + y}, \qquad f(x, y) = 10 e^{2x + y}.$$

- Condición de frontera: $u = u_{\text{ex}}$ sobre todo $\partial \Omega$.

Como todas las derivadas de $2 e^{2x+y}$ son distintas de cero en el dominio, ningún término de truncamiento se anula por simetría casual. Esta prueba mide la convergencia espacial pura en segundo y cuarto orden.

### 2. `Poisson_Neumann`

- Ecuación: $\nabla^2 u = 10 e^{2x + y}$ en $\Omega$.
- Vector de operador: `[0, 0, 2, 0, 2, 0]`, `upwind = False`.
- Solución exacta: $u_{\text{ex}}(x, y) = 2 e^{2x + y}$.
- Condiciones de frontera: Dirichlet $u = u_{\text{ex}}$ en $\Gamma_D$ ($y \ge y_{\text{med}}$) y flujo normal exterior en $\Gamma_N$ ($y < y_{\text{med}}$):

$$\frac{\partial u}{\partial \hat{n}}(x, y) = \nabla u \cdot \hat{n} = (4 n_x + 2 n_y) e^{2x + y}.$$

Este caso evalúa la precisión conjunta de `estimate_cloud_normals` y `apply_ghost_neumann` sobre costas curvas, penínsulas estrechas e islas interiores.

### 3. `Perturbation`

- Ecuación: $v_x u_x + v_y u_y - D \nabla^2 u = f(x, y)$ con $v_x = 1.0$, $v_y = 0.0$ y $D = 10^{-5}$.
- Vector de operador en `codes/problems.py`: `[1.0, 0.0, -1e-5, 0.0, -1e-5, 0.0]`, `upwind = True`.
- Solución exacta:

$$u_{\text{ex}}(x, y) = \left(x^2 - e^{-(1 - x)/D}\right) y (1 - y).$$

- Fuente manufacturada $f(x, y) = -D(u_{xx} + u_{yy}) + u_x$:

$$f(x, y) = -D\left[2 e^{(x-1)/D} - 2 x^2 + y(y - 1)\left(\frac{e^{(x-1)/D}}{D^2} - 2\right)\right] - y(y - 1)\left(2x - \frac{e^{(x-1)/D}}{D}\right).$$

- Condición de frontera: $u = u_{\text{ex}}$ en $\partial \Omega$.

Con difusividad $D = 10^{-5}$, la capa límite exponencial junto a $x = 1$ mide $O(10^{-5})$, dos órdenes de magnitud más delgada que el espaciamiento de Escala 5 ($h \approx 2.8 \times 10^{-3}$). Ese régimen exige upwind separado sin oscilaciones y activa la rama no simétrica UA-AMG de `NativeAMG` ($\alpha_{\text{asym}} > 0.50$).

## Problemas parabólicos y de transporte (`order = 1`)

### 4. `Heat`

- Ecuación: $u_t = \nu \nabla^2 u$ en $\Omega \times [0, 1]$ con $\nu = 0.2$.
- Vector de operador: `[0, 0, 2*0.2, 0, 2*0.2, 0]`, `upwind = False`.
- Solución exacta y condición inicial:

$$u_{\text{ex}}(x, y, t) = e^{-2 \pi^2 \nu t} \sin(\pi x) \sin(\pi y), \qquad u(x, y, 0) = \sin(\pi x) \sin(\pi y).$$

- Condición de frontera: Dirichlet dependiente del tiempo $u = u_{\text{ex}}(x, y, t)$ en $\partial \Omega$.

Como el campo decae más de un orden de magnitud durante $t \in [0, 1]$, cualquier error temporal mayor a $O(\Delta t^4)$ limita de inmediato la precisión del operador espacial de cuarto orden. La prueba comprueba el acoplamiento automático con `BDF4` introducido en `v0.13.2`.

### 5. `Heat_Neumann`

- Ecuación: $u_t = \nu \nabla^2 u$ en $\Omega \times [0, 0.5]$ con $\nu = 0.2$.
- Vector de operador: `[0, 0, 2*0.2, 0, 2*0.2, 0]`, `upwind = False`.
- Solución exacta y condición inicial: idénticas a `Heat`.
- Condiciones de frontera: Dirichlet $u = u_{\text{ex}}$ en $\Gamma_D$ ($y \ge y_{\text{med}}$) y flujo de Neumann variable en el tiempo en $\Gamma_N$ ($y < y_{\text{med}}$):

$$\frac{\partial u}{\partial \hat{n}}(x, y, t) = \pi e^{-2 \pi^2 \nu t}\left[n_x \cos(\pi x)\sin(\pi y) + n_y \sin(\pi x)\cos(\pi y)\right].$$

Este caso prueba el término de frontera $+c_i g_N(p_i, t)$ del nodo fantasma tanto en Crank-Nicolson (`O2`) como en `BDF4` con arranque por Lagrange (`O4`).

### 6. `Advection_Diffusion`

- Ecuación: $u_t = \nu \nabla^2 u - a u_x - b u_y$ en $\Omega \times [0, 1]$ con $\nu = 0.1$, $a = 0.3$ y $b = 0.2$.
- Vector de operador: `[-a, -b, 2*nu, 0, 2*nu, 0]`, `upwind = True`.
- Centro del pulso $(x_c, y_c)$: se elige por lago como el nodo interior ($p_{i,2} = 0$) más cercano en distancia euclidiana al centroide $(\bar{x}, \bar{y})$ de la nube.
- Solución exacta (pulso gaussiano en movimiento con difusión):

$$u_{\text{ex}}(x, y, t) = \frac{1}{4t + 1} \exp\!\left(-\frac{(x - a t - x_c)^2 + (y - b t - y_c)^2}{\nu(4t + 1)}\right).$$

- Condiciones inicial y de frontera: $u(x, y, 0) = u_{\text{ex}}(x, y, 0)$ en $\Omega$ y Dirichlet dependiente del tiempo $u = u_{\text{ex}}(x, y, t)$ en $\partial \Omega$.

El pulso cruza en diagonal nubes irregulares e islas mientras se ensancha por difusión. Un exceso de disipación numérica aplana el pico y las estrellas upwind mal condicionadas generan estelas oscilatorias.

### 7. `Advection_Reaction_Diffusion`

- Ecuación: $u_t = \nu \nabla^2 u - a u_x - b u_y + f_r u + S(x, y, t)$ en $\Omega \times [0, 2]$ con $\nu = 0.2$, $a = 0.1$, $b = 0.1$, $f_r = 0.5$ y decaimiento $\lambda = 0.5$.
- Vector de operador: `[-a, -b, 2*nu, 0, 2*nu, f_r]`, `upwind = True`.
- Solución exacta y fuente manufacturada:

$$u_{\text{ex}}(x, y, t) = \cos(\pi x)\cos(\pi y) e^{-\lambda t},$$

$$S(x, y, t) = (2\nu\pi^2 - \lambda - f_r)\, u_{\text{ex}}(x, y, t) - \pi e^{-\lambda t}\left[a \sin(\pi x)\cos(\pi y) + b \cos(\pi x)\sin(\pi y)\right].$$

- Condiciones inicial y de frontera: $u(x, y, 0) = \cos(\pi x)\cos(\pi y)$ y Dirichlet $u = u_{\text{ex}}(x, y, t)$ en $\partial \Omega$.

Al reunir reacción lineal positiva ($f_r = 0.5$), fuente dependiente del tiempo y horizonte doble $t \in [0, 2]$, esta prueba activa los seis términos del operador a lo largo de miles de pasos temporales.

## Problemas de ondas hiperbólicas (`order = 2`)

### 8. `Wave`

- Ecuación: $u_{tt} = c^2 \nabla^2 u$ en $\Omega \times [0, 1]$ con velocidad $c = \sqrt{0.5}$ y frecuencia angular $\omega = \pi c \sqrt{2} = \pi$.
- Vector de operador: `[0, 0, 2*c^2, 0, 2*c^2, 0]` (`[0, 0, 1, 0, 1, 0]`), `upwind = False`, sin amortiguamiento físico ($\eta = 0$).
- Solución exacta, estado inicial y velocidad analítica:

$$u_{\text{ex}}(x, y, t) = \cos(\omega t)\sin(\pi x)\sin(\pi y), \qquad u(x, y, 0) = \sin(\pi x)\sin(\pi y), \qquad g(x, y, t) = -\omega \sin(\omega t)\sin(\pi x)\sin(\pi y).$$

- Condición de frontera: Dirichlet dependiente del tiempo $u = u_{\text{ex}}(x, y, t)$ en $\partial \Omega$.

Como el amortiguamiento físico es nulo, cualquier valor propio complejo inestable causado por la asimetría de grafos $k$-NN crece de manera exponencial en $t \in [0, 1]$. Esta prueba verifica la estabilidad y el orden de convergencia del filtro resolvente $F_3$ en `O(h^2)` y `O(h^4)`.

### 9. `Wave_Neumann`

- Ecuación: $u_{tt} = c^2 \nabla^2 u$ en $\Omega \times [0, 0.3]$ con $c = 1.0$ y $\omega = \pi \sqrt{2}$.
- Vector de operador: `[0, 0, 2, 0, 2, 0]`, `upwind = False`, sin amortiguamiento ($\eta = 0$).
- Solución exacta y datos iniciales: $u_{\text{ex}}(x, y, t) = \cos(\omega t)\sin(\pi x)\sin(\pi y)$, $u(x, y, 0) = \sin(\pi x)\sin(\pi y)$ y velocidad inicial $u_t(x, y, 0) = 0$.
- Condiciones de frontera: Dirichlet $u = u_{\text{ex}}$ en $\Gamma_D$ ($y \ge y_{\text{med}}$) y flujo oscilatorio en $\Gamma_N$ ($y < y_{\text{med}}$):

$$\frac{\partial u}{\partial \hat{n}}(x, y, t) = \pi \cos(\omega t)\left[n_x \cos(\pi x)\sin(\pi y) + n_y \sin(\pi x)\cos(\pi y)\right].$$

Es la prueba transitoria más exigente del catálogo: ondas sin amortiguamiento se reflejan sobre costas e islas de Neumann y acoplan la eliminación de nodo fantasma con el filtro de velocidad $F_3$.

## Problemas analíticos en los tres estudios focalizados (`codes/run_studies.py`)

Además de las nueve EDP principales, `codes/run_studies.py` evalúa tres montajes analíticos adicionales en los cinco lagos representativos (`Zirahuen`, `Patzcuaro`, `Huron`, `Titicaca`, `Ness`):

1. Operadores biarmónicos y BVP acoplado (`run_biharmonic_study`): evalúa $u(x, y) = \sin(\pi x)\sin(\pi y)$ bajo el operador directo de 14 términos $\nabla^4 u = 4\pi^4 u$, el operador con reacción de 15 términos $\nabla^4 u + 3u = (4\pi^4 + 3)u$ y el sistema acoplado simplemente apoyado $\nabla^2 w = 4\pi^4 \sin(\pi x)\sin(\pi y)$ ($w|_{\partial\Omega} = -2\pi^2 \sin(\pi x)\sin(\pi y)$) seguido de $\nabla^2 u = w$ ($u|_{\partial\Omega} = \sin(\pi x)\sin(\pi y)$).
2. Pico gaussiano pronunciado (`run_adaptivity_study`): resuelve Poisson estacionaria $\nabla^2 u = f$ con frontera Dirichlet para un pico interior centrado en el nodo interior de Escala 1 $(x_c, y_c)$ más próximo al centroide ($\alpha = 80$):

$$u_{\text{ex}}(x, y) = \exp\!\left(-\alpha\left[(x - x_c)^2 + (y - y_c)^2\right]\right), \qquad f(x, y) = 4\alpha\left(\alpha\left[(x - x_c)^2 + (y - y_c)^2\right] - 1\right) u_{\text{ex}}(x, y).$$

3. Escalamiento multi-resolvedor de `NativeAMG` (`run_amg_scaling_study`): reutiliza `Poisson`, `Poisson_Neumann`, `Perturbation`, `Heat` y `Wave` directo desde `codes/problems.py`; en Escala 5 acota el horizonte transitorio a $t \in [0, 0.1]$ en los cuatro carriles para comparar el costo por paso en igualdad de condiciones.

Siguiente: revisa la calibración de nubes, el conteo de corridas, las métricas de error y el archivado histórico en [Protocolo experimental y métricas](protocol.md).
