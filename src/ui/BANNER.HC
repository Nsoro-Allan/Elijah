U0 ElijahBanner() {
  CDoc *doc = DocPut;
  CDC *dc;
  U8 *sprite, *packed;
  I64 i, size;
  if (!doc) return;
  packed=FileRead("BANNER.BIN",&size);
  if (!packed || size!=160*32/2) {
    Free(packed);
    return;
  }
  dc=DCNew(160,32);
  for (i=0;i<size;i++) {
    dc->body[i*2]=packed[i]>>4;
    dc->body[i*2+1]=packed[i]&15;
    if (!dc->body[i*2]) dc->body[i*2]=TRANSPARENT;
    if (!dc->body[i*2+1]) dc->body[i*2+1]=TRANSPARENT;
  }
  Free(packed);
  sprite=DC2Sprite(dc);
  DocSprite(doc,sprite);
  Free(sprite);
  DCDel(dc);
  "\n\n\n\n";
}
