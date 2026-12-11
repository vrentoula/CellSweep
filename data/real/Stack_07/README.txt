Stack_07: folders
  images/      the planes the model reads: the evaluated range Z143-Z160 plus up to 2 context planes on each side (Z141-Z162).
               Annotations (Stack_XX_annotations.xml) cover the evaluated range only.
  full_stack/  the complete acquired focal series of this stack (Z115-Z180, 66 planes, unmodified original pixel values).
               USED ONLY FOR THE DARKNESS-HILL FIT of track refinement (TR): the focus profile of every track is fitted over all
               acquired planes. Not annotated, not model input, not evaluated; planes outside the evaluated range are NOT
               cell-free ground truth. Planes that also appear in images/ are byte-identical copies.
