# Build the report: make (pdflatex + bibtex, TeX Live 2018 or newer); make clean
main.pdf: main.tex refs.bib ieeeconf.cls IEEEtran.bst $(wildcard tables/*.tex figures/*)
	pdflatex -interaction=nonstopmode -halt-on-error main
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main
	pdflatex -interaction=nonstopmode -halt-on-error main

# Sources + PDF for the course submission ("only papers submitted with .tex sources are evaluated")
dist: main.pdf
	rm -f report_sources.zip
	zip -q -r report_sources.zip main.pdf main.tex refs.bib ieeeconf.cls IEEEtran.bst Makefile tables figures

clean:
	rm -f main.aux main.bbl main.blg main.log main.out report_sources.zip

.PHONY: clean dist
