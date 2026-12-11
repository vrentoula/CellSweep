Stack_09: folders
  images/      the planes the model reads: the evaluated range Z143-Z157 plus up to 2 context planes on each side (Z143-Z157).
               Annotations (Stack_XX_annotations.xml) cover the evaluated range only.
  full_stack/  the complete acquired focal series of this stack (Z143-Z157, 15 planes, unmodified original pixel values).
               USED ONLY FOR THE DARKNESS-HILL FIT of track refinement (TR): the focus profile of every track is fitted over all
               acquired planes. Not annotated, not model input, not evaluated; planes outside the evaluated range are NOT
               cell-free ground truth. Planes that also appear in images/ are byte-identical copies.
