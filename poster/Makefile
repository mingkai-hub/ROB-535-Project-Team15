# Poster: pdflatex twice (the layout uses absolute positions on the page).
main.pdf: main.tex tables/*.tex figures/*.pdf
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

clean:
	rm -f main.aux main.log main.out

.PHONY: clean
