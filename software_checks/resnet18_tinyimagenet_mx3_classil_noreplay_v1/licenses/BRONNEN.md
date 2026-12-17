# Herkomst van code

- De drie MX-codecs en de numerieke truncatieregels komen uit de bestaande
  onderzoeksbundel `mx_triple_scale64_pilot5_v1.zip` van dit project.
- De modelopbouw en oorspronkelijke JOINT-configuratie zijn gebaseerd op
  Mammoth, de code bij Buzzega et al., NeurIPS 2020. Het oorspronkelijke
  MIT-licentiebestand staat in `Mammoth_LICENSE.txt`. Aangepaste onderdelen
  worden in de moduledocstrings en `CODEWIJZIGINGEN.md` vermeld.
- Het recursieve distillatiepatroon en de soft-cross-entropy komen uit het
  door de gebruiker aangeleverde `Any-Precision-DNNs-master.zip`, zoals ook
  gebruikt in de eerdere eigen proefbundels. De meegeleverde oorspronkelijke
  licentie is CC BY-NC 4.0; de volledige tekst staat in
  `AnyPrecision_CC_BY_NC_4.0.md`. Oorspronkelijke train- en lossbestanden zijn
  onder `provenance/` opgenomen voor controle van de herkomst.

De losse dataset wordt vanaf de officiële Stanford-bron opgehaald en is niet
in dit softwarepakket opgenomen. Er wordt geen nieuwe licentie geclaimd op
code, beelden of gegevens van derden.
