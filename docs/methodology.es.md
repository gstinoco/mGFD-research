# Formulación matemática

Esta página reúne la formulación matemática completa implementada en `mGFD v0.13.2` y evaluada en las `5,770` corridas de `mGFD-research`. Cada apartado abre con un resumen breve en lenguaje llano antes de entrar en las matrices, cotas de estabilidad y algoritmos discretos.

!!! tip "Cómo recorrer la referencia técnica"
    Aquí encontrarás la discretización numérica y los algoritmos de resolución. Continúa en [Problemas de prueba (9 EDP)](methodology/problems.md) para consultar las ecuaciones exactas, soluciones analíticas y reglas de frontera de cada problema, y en [Protocolo experimental y métricas](methodology/protocol.md) para revisar la calibración de nubes, el diseño de corridas, las fórmulas de error y el archivado histórico. Si buscas guías prácticas de código en Python, visita la [Documentación oficial de mGFD](https://gstinoco.github.io/mGFD/es/).

## 1. Operador general de segundo orden y consistencia local de Taylor

En términos simples, `mGFD` sustituye las mallas clásicas de diferencias finitas por combinaciones lineales armadas directo con los puntos vecinos más cercanos. Nunca se construye una triangulación, una malla poligonal ni una tabla de elementos.

Sea $P = \{p_i = (x_i, y_i)\}_{i=1}^m$ una nube desestructurada en 2D donde cada nodo lleva un único índice global $i \in \{1, \dots, m\}$. Sobre esta nube consideramos el operador diferencial lineal de segundo orden $L$:

$$L u = A u_{xx} + B u_{xy} + C u_{yy} + D u_x + E u_y + F u,$$

donde $A, B, C$ rigen la difusión o la dispersión ondulatoria, $D, E$ fijan la velocidad advectiva y $F$ es el coeficiente lineal de reacción.

<figure class="mgfd-figure" markdown="block">
![Distribución arbitraria de nodos en 2D](images/methodology_nodes.png)
<figcaption markdown="span">Fig 1. Distribución desestructurada de nodos en un dominio bidimensional.</figcaption>
</figure>

Alrededor de cada nodo central $p_i = (x_i, y_i)$ se selecciona una estrella local de $n_i$ vecinos $\{p_j = (x_j, y_j)\}_{j=1}^{n_i}$ con desplazamientos relativos:

$$\Delta x_j = x_j - x_i, \qquad \Delta y_j = y_j - y_i \qquad (j = 1, \dots, n_i).$$

El operador discreto $L_0$ aproxima $L u(p_i)$ como combinación lineal de los valores nodales dentro de la estrella:

$$L_0 u(p_i) = \Gamma_0 u(p_i) + \sum_{j=1}^{n_i} \Gamma_j u(p_j).$$

Para una función suave $u \in C^3(\bar{\Omega})$ cuyas derivadas parciales terceras cumplen $M_3 = \max_{|\alpha|=3} |D^\alpha u|$, la serie de Taylor de $u(p_j)$ alrededor de $p_i$ dice:

$$u(p_j) = u(p_i) + \Delta x_j u_x(p_i) + \Delta y_j u_y(p_i) + \frac{\Delta x_j^2}{2} u_{xx}(p_i) + \Delta x_j \Delta y_j u_{xy}(p_i) + \frac{\Delta y_j^2}{2} u_{yy}(p_i) + R_j,$$

con residuo acotado por $|R_j| \le \frac{1}{6} M_3 h_i^3$ y radio de estrella $h_i = \max_{1 \le j \le n_i} \|p_j - p_i\|_2$. Al sustituir esta expansión en $L_0 u(p_i)$ e igualar los coeficientes de $u$ y sus cinco primeras y segundas derivadas con $L u(p_i)$, se obtiene el sistema de consistencia $5 \times n_i$ dado por $M \boldsymbol{\Gamma} = \boldsymbol{\beta}$ para $\boldsymbol{\Gamma} = (\Gamma_1, \dots, \Gamma_{n_i})^T$:

$$
\begin{pmatrix}
\Delta x_1 & \dots & \Delta x_{n_i} \\
\Delta y_1 & \dots & \Delta y_{n_i} \\
\Delta x_1^2 & \dots & \Delta x_{n_i}^2 \\
\Delta x_1 \Delta y_1 & \dots & \Delta x_{n_i} \Delta y_{n_i} \\
\Delta y_1^2 & \dots & \Delta y_{n_i}^2
\end{pmatrix}
\begin{pmatrix}
\Gamma_1 \\
\Gamma_2 \\
\vdots \\
\Gamma_{n_i}
\end{pmatrix}
=
\begin{pmatrix}
D(p_i) \\
E(p_i) \\
2 A(p_i) \\
B(p_i) \\
2 C(p_i)
\end{pmatrix}.
$$

Como las filas de $\Delta x_j^2$ y $\Delta y_j^2$ absorben el factor $1/2$ de Taylor, el lado derecho lleva $2A$ y $2C$. El vector de 6 coeficientes en `PDE(operator=...)` adopta así el orden `[D, E, 2*A, B, 2*C, F]`. Una vez calculado $\boldsymbol{\Gamma}$, el coeficiente central sale de la identidad de orden cero:

$$\Gamma_0 = F(p_i) - \sum_{j=1}^{n_i} \Gamma_j.$$

<figure class="mgfd-figure" markdown="block">
![Selección de estrella local alrededor de un nodo](images/methodology_neighbors.png)
<figcaption markdown="span">Fig 2. Estrella local de vecinos elegida alrededor de un nodo central.</figcaption>
</figure>

El sistema admite solución consistente siempre que $M$ tenga rango completo 5. En geometría, esto exige que los vecinos no sean colineales ni caigan todos sobre una sola sección cónica (circunferencia, elipse, parábola, hipérbola o par de rectas) que pase por $p_i$. Tomar $n_i > 5$ (por defecto $n_i = 16$ en `spatial_order=2`) hace subdeterminado a $M \boldsymbol{\Gamma} = \boldsymbol{\beta}$ y da redundancia angular sobre nubes irregulares. En estrellas interiores no simétricas de segundo orden, `mGFD v0.13.2` también cancela los términos cúbicos dominantes cuando el rango lo permite, lo que mejora la precisión $O(h^2)$ sin ensanchar el soporte.

## 2. Escalado adimensional y pseudoinversa SVD de Moore-Penrose sin parámetros

Conforme el espaciamiento $h_i$ disminuye al refinar la nube, las potencias $\Delta x_j$ y $\Delta x_j^4$ abarcan muchos órdenes de magnitud y degradan el número de condición de $M$. Escalar cada estrella a radio unitario antes de factorizar elimina por completo esa dependencia de escala.

En cada nodo $p_i$, `mGFD` calcula el radio local $r_{\max} = \max_{1 \le j \le n_i} \|p_j - p_i\|_2$ y define coordenadas adimensionales:

$$\hat{x}_j = \frac{\Delta x_j}{r_{\max}}, \qquad \hat{y}_j = \frac{\Delta y_j}{r_{\max}}.$$

Reescribir el sistema de consistencia en $(\hat{x}_j, \hat{y}_j)$ genera $\hat{M} \boldsymbol{\Gamma} = \hat{\boldsymbol{\beta}}$, donde cada entrada de orden $k$ en $\boldsymbol{\beta}$ se multiplica por $r_{\max}^{-k}$ ($r_{\max}^{-1}$ en primeras derivadas, $r_{\max}^{-2}$ en segundas y así sucesivamente). El condicionamiento de $\hat{M}$ depende solo de la geometría angular local, nunca de las unidades físicas del problema.

Como $\hat{M} \boldsymbol{\Gamma} = \hat{\boldsymbol{\beta}}$ es subdeterminado para $n_i > 5$, `mGFD` toma la única solución de norma euclidiana mínima mediante la pseudoinversa SVD de Moore-Penrose:

$$\boldsymbol{\Gamma} = \hat{M}^+ \hat{\boldsymbol{\beta}} = \arg\min_{\hat{M}\boldsymbol{\Gamma} = \hat{\boldsymbol{\beta}}} \|\boldsymbol{\Gamma}\|_2.$$

No se emplean funciones de peso radiales ni parámetros de forma ajustables por el usuario. El ensamblaje se mantiene rápido, reproduce polinomios cuadráticos en `spatial_order=2` y cuárticos en `spatial_order=4` hasta precisión de máquina, y evita recalibraciones al cambiar de dominio o resolución.

## 3. Operadores de cuarto orden ($O(h^4)$), cascada de Lebesgue y ecuación biarmónica

Los operadores de cuarto orden ajustan un polinomio de grado 4 alrededor de cada nodo para que el error baje cerca de $16\times$ cada vez que el espaciamiento se divide entre dos. Cerca de bahías agudas o islas angostas, una estrella sesgada puede sobreajustarse; una comprobación local de razón de Lebesgue detecta esas filas y baja su grado de forma individual.

Con `spatial_order=4`, la base adimensional de Taylor reúne los 14 monomios no constantes en 2D hasta grado 4 (2 lineales, 3 cuadráticos, 4 cúbicos y 5 cuárticos):

$$\mathbf{m}(\hat{x}_j, \hat{y}_j) = \left(\hat{x}_j, \hat{y}_j, \tfrac{1}{2}\hat{x}_j^2, \hat{x}_j \hat{y}_j, \tfrac{1}{2}\hat{y}_j^2, \tfrac{1}{6}\hat{x}_j^3, \tfrac{1}{2}\hat{x}_j^2 \hat{y}_j, \tfrac{1}{2}\hat{x}_j \hat{y}_j^2, \tfrac{1}{6}\hat{y}_j^3, \tfrac{1}{24}\hat{x}_j^4, \tfrac{1}{6}\hat{x}_j^3 \hat{y}_j, \tfrac{1}{4}\hat{x}_j^2 \hat{y}_j^2, \tfrac{1}{6}\hat{x}_j \hat{y}_j^3, \tfrac{1}{24}\hat{y}_j^4\right)^T \in \mathbb{R}^{14}.$$

El sistema escalado $14 \times n_i$ se resuelve con la misma pseudoinversa SVD y al menos $n_i = 20$ vecinos equilibrados por cuadrantes (el benchmark fija $n_i = 25$).

### Cascada local de estabilidad de Lebesgue

Extrapolar polinomios de grado alto sobre estrellas cargadas hacia un solo lado produce coeficientes grandes con signos alternados, un efecto equivalente al fenómeno de Runge en 1D. Bastan unas cuantas filas así en la matriz global $K$ para introducir valores propios con parte real positiva e inestabilizar la integración temporal.

Para conservar convergencia de cuarto orden en el interior sin arriesgar estabilidad espectral, cada fila difusiva o elíptica comprueba diagonal central negativa ($\Gamma_0 < 0$) y razón local de Lebesgue acotada:

$$\Lambda_i = \frac{1}{|\Gamma_0|} \sum_{j=1}^{n_i} |\Gamma_j| \le \Lambda_{\max}.$$

Las filas interiores usan $\Lambda_{\max} = 6.0$; las estrellas que tocan nodos de Neumann aplican un techo más estricto $\Lambda_{\max} = 1.5$ para impedir amplificación del complemento de Schur en la frontera. Si una estrella próxima al borde viola estas condiciones, solo esa fila desciende a un operador cúbico de 9 monomios ($O(h^3)$) y, si persiste el exceso, al operador SVD de segundo orden de 5 monomios ($O(h^2)$). Casi todo el interior permanece en cuarto orden, así que el error global sigue $\mathcal{O}(h^4)$ con $\max \operatorname{Re}(\lambda) < 0$.

### Operadores directos de cuarto orden y ecuación biarmónica

Como la base de 14 monomios contiene de forma explícita $u_{xxxx}$, $u_{xxyy}$ y $u_{yyyy}$, `mGFD` admite vectores de operador de 14 y 15 entradas en `spatial_order=4`. Al compensar los denominadores $1/24$ y $1/4$ de $\mathbf{m}$, el operador biarmónico directo $\nabla^4 u + \sigma u = u_{xxxx} + 2 u_{xxyy} + u_{yyyy} + \sigma u$ se escribe con el vector disperso:

$$L_{15}[9] = 24, \qquad L_{15}[11] = 8, \qquad L_{15}[13] = 24, \qquad L_{15}[14] = \sigma,$$

con ceros en el resto de posiciones. Para problemas de frontera simplemente apoyados ($u = g_1$ y $\nabla^2 u = g_2$ en $\partial \Omega$), el mismo resolvedor ejecuta la descomposición acoplada $\nabla^2 w = f$, $\nabla^2 u = w$ tanto en $O(h^2)$ como en $O(h^4)$.

## 4. Estrellas equilibradas, normales exteriores, nodo fantasma en Neumann y upwind separado

Las costas de lagos reales con penínsulas angostas e islas ponen a prueba tres mecanismos geométricos: agrupamiento unilateral de vecinos, inclinación de normales en bordes curvos y oscilaciones en advección fuerte. `mGFD v0.13.2` resuelve los tres directamente en el ensamblaje espacial.

### Estrellas equilibradas por cuadrantes

Las búsquedas $k$-NN simples cerca de bahías cóncavas suelen concentrar los vecinos en un solo sector alrededor de $p_i$. `find_neighbors_balanced` divide los candidatos en cuatro cuadrantes cartesianos y toma puntos por turnos hasta completar la cuota mínima y cumplir $\kappa(M M^T) < 100$ en la matriz de momentos angulares. En la frontera, una auditoría comprueba además la presencia de nodos interiores cercanos.

### Estimación de normales unitarias exteriores

`estimate_cloud_normals` estima las normales unitarias exteriores $\hat{n}_i = (n_x, n_y)$ desde las coordenadas de la nube sin necesitar curvas CAD externas. El contorno exterior (`flag = 1`) y los contornos de islas (`flag = 2`) se indexan en árboles KD separados para que islas cercanas nunca distorsionen la tangente exterior. En arcos suaves, un ajuste cuadrático local refina la tangente PCA y cancela el sesgo $O(h)$ por espaciamiento desigual; en esquinas y puntas agudas, el cálculo cambia a la bisectriz geométrica del ángulo. El sentido exterior se fija con el nodo interior más próximo y se comprueba coherencia local a lo largo del contorno.

### Condiciones de Dirichlet y eliminación de nodo fantasma en Neumann

En un nodo de Dirichlet $p_i \in \Gamma_D$, la matriz global $K$ impone $u(p_i) = g_D(p_i)$ con una fila identidad ($K_{ii} = 1$, $K_{ij} = 0$ para $j \ne i$).

En un nodo de Neumann $p_i \in \Gamma_N$ de cualquier operador con término difusivo u ondulatorio de segundo orden, `apply_ghost_neumann` proyecta un punto virtual exterior $p_i^* = p_i + h_i \hat{n}_i$ sobre la normal exterior. Con el mismo esquema SVD de Taylor sin parámetros sobre la estrella aumentada $\{p_i^*\} \cup \mathcal{S}_i$, construye los operadores discretos tanto de la EDP como de la derivada normal:

$$L_0 u(p_i) = g_0 u_i + \sum_{j \in \mathcal{S}_i} g_j u_j + g_* u_*, \qquad \frac{\partial u}{\partial \hat{n}}(p_i) \approx a_0 u_i + \sum_{j \in \mathcal{S}_i} a_j u_j + a_* u_* = g_N(p_i).$$

Despejar $u_*$ de la segunda igualdad y sustituirlo en la primera elimina la incógnita fantasma de manera exacta:

$$L_0 u(p_i) = \left(g_0 - c_i a_0\right) u_i + \sum_{j \in \mathcal{S}_i} \left(g_j - c_i a_j\right) u_j + c_i g_N(p_i), \qquad c_i = \frac{g_*}{a_*}.$$

La matriz dispersa global conserva su tamaño $m \times m$ sin incógnitas adicionales. Cada fila con nodo fantasma preserva el espacio nulo constante y pasa cuatro filtros de estabilidad: signos físicos de flujo ($a_* > 0$ y $\operatorname{sign}(\Delta) g_* > 0$), signo físico en la diagonal, cota de Lebesgue ($\Lambda_i \le 2.5$) y dominancia de Gershgorin en el subbloque de Neumann. En puntas extremas que incumplen estas cotas (o cuando se activa `symmetric=True` en ondas $O(h^2)$), esa fila puntual pasa a un operador direccional de flujo de suma cero:

$$\sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})} \Delta x_j = n_x, \qquad \sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})} \Delta y_j = n_y, \qquad \Gamma_0^{(\hat{n})} = -\sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})}.$$

Cuando un problema estacionario tiene únicamente fronteras de Neumann ($\Gamma_D = \emptyset$), sumar cualquier constante $c \in \mathbb{R}$ a $u$ no cambia ni $L u$ ni $\partial u / \partial \hat{n}$. `mGFD` elimina ese espacio nulo unidimensional al fijar un potencial de referencia, $u(p_0) = 0$, con una fila identidad en el índice 0.

### Upwind con separación de operador

En flujos dominados por advección con número de Péclet alto, los operadores centrados producen oscilaciones espaciales espurias. Restringir los vecinos al semiplano aguas arriba $\vec{v}(p_i) \cdot (\Delta x_j, \Delta y_j) \le 0$ respeta la dirección del transporte (Fig. 3).

<figure class="mgfd-figure" markdown="block">
![Selección upwind de vecinos en el semiplano aguas arriba](images/methodology_upwind.png)
<figcaption markdown="span">Fig 3. Selección de vecinos aguas arriba respecto al vector local de velocidad advectiva.</figcaption>
</figure>

Sin embargo, discretizar la difusión de segundo orden en una estrella estrictamente unilateral aumenta el error difusivo. `assemble_operator_matrix` resuelve ese conflicto al separar el operador en dos partes:

$$L u = \underbrace{(A u_{xx} + B u_{xy} + C u_{yy} + F u)}_{\text{estrella equilibrada isotrópica}} + \underbrace{(D u_x + E u_y)}_{\text{estrella upwind aguas arriba}}.$$

Difusión, reacción y fronteras se ensamblan sobre estrellas equilibradas; la advección de primer orden se ensambla sobre el semiplano aguas arriba y se suma directo en la misma matriz dispersa CSR $K$. La separación funciona igual en `spatial_order=2` y `spatial_order=4` sin introducir viscosidad artificial.

## 5. Integración temporal, filtro resolvente $F_3$ y sistema global por bloques

La precisión en problemas transitorios exige igualar el orden temporal con el espacial sin reconstruir la matriz lineal en cada paso. En `v0.13.2`, las ecuaciones parabólicas acoplan `BDF4` con cuarto orden espacial y las ondas hiperbólicas combinan Newmark trapezoidal con un filtro resolvente de velocidad que amortigua el ruido asimétrico de grafos $k$-NN.

### Ecuaciones parabólicas (primer orden en tiempo)

Para ecuaciones parabólicas y de transporte $\frac{\partial u}{\partial t} = L u + f(x, y, t)$, `mGFD` ofrece el método implícito $\theta$ (Crank-Nicolson $\theta = 0.5$ por defecto en `spatial_order=2`) y fórmulas de diferenciación hacia atrás (`bdf2`, `bdf3`, `bdf4`):

$$\frac{\mathbf{u}^{n+1} - \mathbf{u}^n}{\Delta t} = \theta K \mathbf{u}^{n+1} + (1 - \theta) K \mathbf{u}^n + \mathbf{f}_{\text{eff}}^{n+\theta}, \qquad (I - \beta_p \Delta t \, K) \mathbf{u}^{n} = \sum_{j=1}^{p} c_j \mathbf{u}^{n-j} + \beta_p \Delta t \, \mathbf{f}_{\text{eff}}^{n}.$$

El forzamiento efectivo $\mathbf{f}_{\text{eff}}$ incorpora el término $+c_i g_N(p_i, t)$ directamente en las filas de Neumann eliminadas con nodo fantasma. Con `time_scheme="auto"`, las corridas en cuarto orden espacial activan de manera automática `BDF4` ($\beta_4 = 12/25$, $c = [48/25, -36/25, 16/25, -3/25]$) y arrancan los tres primeros pasos mediante Crank-Nicolson subpasado con datos de frontera y fuente interpolados por Lagrange. Así el error temporal se iguala al orden $O(h^4)$ espacial con una única matriz fija por simulación.

### Ecuaciones hiperbólicas y filtro resolvente real $F_3$

En la ecuación de onda $\frac{\partial^2 u}{\partial t^2} + \eta \frac{\partial u}{\partial t} = c^2 (u_{xx} + u_{yy}) + f(x, y, t)$, los grafos $k$-NN desestructurados tienen entre `18%` y `24%` de aristas unidireccionales ($p_j \in \mathcal{S}_i$ sin que $p_i \in \mathcal{S}_j$). Eso descompone la matriz espacial en una parte simétrica y una antisimétrica no nula:

$$K = K_{\text{sym}} + K_{\text{skew}}, \qquad K_{\text{skew}} = \frac{1}{2}(K - K^T) \ne 0.$$

Aunque todos los valores propios cumplan $\max \operatorname{Re}(\lambda) < 0$, los modos de alta frecuencia aparecen en pares complejos conjugados $\lambda = -\mu \pm i \omega$. En segundo orden temporal, su tasa semidiscreta exacta de crecimiento es $\operatorname{Re}(\sqrt{\lambda}) \approx |\omega| / (2\sqrt{\mu}) \propto c/h > 0$, suficiente para desestabilizar ondas sin amortiguamiento en horizontes largos si no se atenúa esa banda.

La marcha en tiempo usa la formulación exacta en $(u, v, a)$ de Newmark-$\beta$ y Hilber-Hughes-Taylor ($\alpha$, con $\alpha = 0.0$, $\beta = 0.25$ y $\gamma = 0.5$ por defecto):

$$u^{n+1} = u^n + \Delta t \, v^n + \Delta t^2 \left[\left(\frac{1}{2} - \beta\right) a^n + \beta a^{n+1}\right], \qquad v^{n+1} = v^n + \Delta t \left[(1 - \gamma) a^n + \gamma a^{n+1}\right].$$

Por defecto (`symmetric=False`, `wave_filter=True`), cada paso implícito aplica un filtro resolvente real de tercer orden $F_3$ sobre la velocidad $\mathbf{v}^{n+1}$:

$$R = (I - \tau_f K)^{-1}, \qquad \tau_f = \frac{h_{\text{avg}}^2}{c^2}, \qquad F_3(\mathbf{v}) = 3 R \mathbf{v} - 3 R^2 \mathbf{v} + R^3 \mathbf{v},$$

y resincroniza la aceleración mediante $\mathbf{a}^{n+1} = K \mathbf{u}^{n+1} - \eta \mathbf{v}^{n+1} + \mathbf{f}_{\text{eff}}^{n+1}$ (con derivadas temporales de cuarto orden en frontera cuando `spatial_order=4`). Sobre cualquier modo propio de valor $\lambda$, la respuesta exacta del filtro es:

$$F_3(\lambda) = 1 + \frac{(\tau_f \lambda)^3}{(1 - \tau_f \lambda)^3}.$$

Para ondas físicas bien resueltas ($\tau_f |\lambda| = (k h_{\text{avg}})^2 \ll 1$), cada paso introduce una perturbación de orden $O((k h_{\text{avg}})^6)$; tras $O(1/h)$ pasos el error global del filtro queda en $O(h^5)$, por debajo de los errores espaciales $O(h^2)$ y $O(h^4)$. En modos de escala de malla ($\tau_f |\lambda| = O(1)$), $|F_3(\lambda)| < 1$ amortigua la energía asimétrica a ritmo $O(c/h)$. La matriz del filtro $A_f = I_{\text{pde}}(I - \tau_f K) + I_D + I_{\text{fb}} K$ conserva el patrón disperso exacto de $K$ (sin relleno $K^2$) y mantiene número de condición $O(1)$ independiente de $N$. En `spsolve` de CPU se factoriza una sola vez con SuperLU; en CPU iterativo y CUDA converge en pocas iteraciones de BiCGSTAB con Jacobi sin armar una segunda jerarquía AMG.

Cuando se solicita simetría interior estricta ($K_{\Omega\Omega} = K_{\Omega\Omega}^T \le 0$) en segundo orden (`spatial_order=2, symmetric=True`), `mGFD` aplica simetrización conservativa del laplaciano a los términos positivos fuera de la diagonal $G_{\Omega\Omega} = \max(0, K_{\Omega\Omega,\text{off}})$ sin alterar el acoplamiento con la frontera $K_{\Omega\Gamma}$:

$$G_{\Omega\Omega,\text{sym}} = \frac{1}{2}(G_{\Omega\Omega} + G_{\Omega\Omega}^T), \qquad D_{ii} = -\sum_{j \in \Omega, j \ne i} (G_{\Omega\Omega,\text{sym}})_{ij} - \sum_{j \in \Gamma} (K_{\Omega\Gamma})_{ij}, \qquad K_{\Omega\Omega} = G_{\Omega\Omega,\text{sym}} + \operatorname{diag}(D).$$

### Selección automática de paso CFL

`estimate_cfl_dt` calcula un espaciamiento característico $h_{\text{char}} = \max(h_{\min}, 0.25\, h_{\text{avg}})$ y determina el paso máximo de tiempo a partir de los coeficientes físicos:

$$\Delta t_{\max} = \text{CFL} \cdot \frac{h_{\text{char}}}{V_{\text{adv}} + \sqrt{\nu}} \quad (\text{orden 1}), \qquad \Delta t_{\max} = 0.60 \cdot \text{CFL} \cdot \frac{h_{\text{char}}}{c \sqrt{2}} \quad (\text{orden 2}).$$

### Sistema lineal global invariante en el tiempo

Si se ordenan las incógnitas en nodos interiores $\Omega$, frontera de Dirichlet $D$ y frontera de Neumann $N$, ambos integradores implícitos (parabólico e hiperbólico) arman un único sistema lineal por bloques en $t = 0$:

$$
\begin{pmatrix}
c_{\text{lhs}} I - \beta_\alpha K_{\Omega\Omega} & -\beta_\alpha K_{\Omega D} & -\beta_\alpha K_{\Omega N} \\
0 & I & 0 \\
K_{N\Omega}^{(\hat{n})} & K_{ND}^{(\hat{n})} & K_{NN}^{(\hat{n})}
\end{pmatrix}
\begin{pmatrix}
\mathbf{u}_\Omega^{n+1} \\
\mathbf{u}_D^{n+1} \\
\mathbf{u}_N^{n+1}
\end{pmatrix}
=
\begin{pmatrix}
\mathbf{f}_{\text{int}}^n \\
\mathbf{g}_D(t_{n+1}) \\
\mathbf{g}_N(t_{n+1})
\end{pmatrix}.
$$

En esquemas parabólicos $\theta$ se tiene $c_{\text{lhs}} = 1$ y $\beta_\alpha = \theta \Delta t$ (o $\beta_p \Delta t$ en `BDFp`). En ondas Newmark/HHT-$\alpha$ se cumple $c_{\text{lhs}} = 1 + \gamma \eta \Delta t$ y $\beta_\alpha = \beta (1 + \alpha) \Delta t^2$. En las filas de Neumann eliminadas por nodo fantasma, el tercer bloque contiene el operador eliminado $(c_{\text{lhs}} I - \beta_\alpha K_{N\cdot}^{\text{ghost}})$ y suma $+c_i g_N$ al lado derecho. Como la matriz izquierda permanece fija durante toda la integración, la factorización LU dispersa o la jerarquía `NativeAMG` se construye una vez en $t = 0$ y se reutiliza en cada paso.

## 6. Adaptatividad sin malla, `NativeAMG` e interfaces multicapa

El refinamiento uniforme desperdicia grados de libertad en picos locales y encarece los resolvedores directos LU en nubes 2D grandes. `mGFD` combina refinamiento local sobre la nube con un precondicionador multimalla algebraico propio que corre en CPU y en VRAM de CUDA.

### Adaptatividad sin malla orientada a error

`Solver.solve_adaptive` ejecuta un ciclo iterativo de resolver, estimar, marcar y refinar directo sobre el arreglo de puntos $P$:

1. Estimación local (`compute_error_indicator`): evalúa un indicador nodal $\eta_i$ mediante magnitud del gradiente (`gradient`), curvatura laplaciana (`curvature`), defecto jerárquico entre operadores de cuarto y segundo orden (`residual`) o una combinación escalada (`combined`).
2. Marcado de Dörfler: ordena los nodos de mayor a menor $\eta_i$ y marca el subconjunto mínimo $\mathcal{M}$ que concentra una fracción $\theta \in (0, 1)$ de la energía cuadrática total ($\sum_{i \in \mathcal{M}} \eta_i^2 \ge \theta \sum_{i=1}^m \eta_i^2$), seguido de cierre de gradación local 2:1 para suavizar saltos de densidad.
3. Inserción sin fugas (`refine_cloud`): inserta nuevos nodos interiores en los centroides de los mayores sectores angulares vacíos de Voronoi alrededor de cada nodo marcado. Cada candidato pasa filtros de espaciamiento de frontera y pruebas de semiplano con normales exteriores para impedir fugas fuera de costas cóncavas o dentro de islas.

### Resolvedores de Krylov precondicionados y `NativeAMG`

Antes de iterar (`cg`, `bicgstab`, `gmres`), `LinearSystemSolver` elimina algebraicamente las filas identidad de Dirichlet y normaliza el signo de las filas interiores ($D_s A x = D_s b$) para asegurar diagonal positiva. `NativeAMG` construye un ciclo V multinivel mediante agregación voraz en 3 pasadas compilada en Numba y clasifica la asimetría del operador con una métrica invariante de escala:

$$\alpha_{\text{asym}} = \frac{\|D^{-1} A - (D^{-1} A)^T\|_F}{\|D^{-1} A\|_F}.$$

Cuando $\alpha_{\text{asym}} \le 0.50$ (operadores elípticos, parabólicos, hiperbólicos y de Neumann mixtos), `NativeAMG` selecciona agregación suavizada (SA-AMG) con suavizado de prolongación tipo Jacobi amortiguado. Cuando $\alpha_{\text{asym}} > 0.50$ (advección upwind muy asimétrica y perturbación singular), cambia a agregación sin suavizado (UA-AMG, $P = T$, $R = T^T$) para evitar acoplamientos inestables en niveles gruesos. En CPU, el suavizado simétrico de Gauss-Seidel (adelante y atrás) conserva la simetría para PCG; en CUDA, un ciclo V residente en VRAM con Jacobi amortiguado fusionado y solución directa del nivel grueso en GPU evita transferencias CPU-GPU en cada paso y arranca cada iteración transitoria desde $\mathbf{u}^n$.

### Coeficientes discontinuos (interfaces multicapa)

En medios estratificados donde la difusividad salta a través de una interfaz interna ($\nu_1 \ne \nu_2$), la continuidad de flujo exige igualar derivadas normales a ambos lados:

$$\nu_1 \frac{\partial u}{\partial \hat{n}}(p_i) = \nu_2 \frac{\partial u}{\partial \hat{n}}(p_i).$$

<figure class="mgfd-figure" markdown="block">
![Proyección de nodo fantasma en una interfaz interna](images/methodology_ghost.png)
<figcaption markdown="span">Fig 4. Proyección de un nodo fantasma a través de una interfaz interna con salto de coeficientes.</figcaption>
</figure>

Proyectar nodos fantasma a lo largo de $\hat{n}$ acopla los nodos reales de la interfaz con ambos subdominios dentro de la matriz dispersa global y conserva el flujo normal continuo sin malla auxiliar.

Siguiente: consulta el catálogo completo de las 9 EDP y sus soluciones analíticas en [Problemas de prueba (9 EDP)](methodology/problems.md).
