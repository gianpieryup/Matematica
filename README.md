# Matemática — Facultad

Material académico de la facultad: apuntes, libros y exámenes organizados por materia.

## Estructura

- `Algebra I/` — Material de Álgebra I
- `Algebra Lineal/` — Material de Álgebra Lineal
- `Calculo Avanzado/` — Material de Cálculo Avanzado
- `Calculo Numerico/` — Apuntes, exámenes y correcciones de Cálculo Numérico

## Visualizar archivos `.tex`

Los archivos `.tex` son código fuente de LaTeX y no se pueden abrir directamente como un PDF. Opciones para verlos:

- **Compilar a PDF** (recomendado): usa `pdflatex`, `xelatex` o una app como TeXworks, TeXstudio o Overleaf (online).
  ```bash
  pdflatex archivo.tex
  ```
- **Previsualización en el editor**: extensiones como *LaTeX Workshop* (VS Code) o *LaTeX Utilities* permiten ver el PDF compilado en vivo.
- **Leer el código**: los `.tex` son texto plano; puedes abrirlos en cualquier editor para revisar el contenido.
- **Presentaciones**: para diapositivas en LaTeX se usa la clase `beamer` (`\documentclass{beamer}`).

## Notación

$$\{ f \in \mathbb{R}_4[X] \}$$

Polinomios de coeficientes reales hasta grado 4.

## Archivos sueltos

- `Abbott - Understanding Analysis.pdf` — Libro de análisis real
- `LAROTONDO ANALISIS 1.pdf` — Apuntes de Análisis 1
- `El numero e.pdf`

---

*Repositorio de estudio personal.*

---

## Transcripción de las imágenes

### Símbolos MCD / MCCM

**Definición 5.8.** Dados $a, b \in \mathbb{N}$, el *mínimo común múltiplo* de $a$ y $b$, al cual notaremos $[a : b]$, es $m \in \mathbb{N}$ tal que $a \mid m$, $b \mid m$ y, si $t$ es un múltiplo común de $a$ y $b$, entonces $m \mid t$. La noción es extensible a $\mathbb{Z}$ del mismo modo que se generalizó el máximo común divisor.

### Series de Taylor

$$
\sin x = \sum_{n=0}^{\infty} (-1)^n \frac{x^{2n+1}}{(2n+1)!} = x - \frac{x^3}{3!} + \frac{x^5}{5!} - \frac{x^7}{7!} + \dots
$$

$$
\cos x = \sum_{n=0}^{\infty} (-1)^n \frac{x^{2n}}{(2n)!} = 1 - \frac{x^2}{2!} + \frac{x^4}{4!} - \frac{x^6}{6!} + \dots
$$

$$
e^x = \sum_{n=0}^{\infty} \frac{x^n}{n!} = 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \dots
$$