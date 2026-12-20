-- Equation references in the style of arXiv:2508.01793v3: "(3)" in running text and
-- "Equation (3)" at the start of a sentence, written as \eqref before Quarto's crossref
-- filter sees the citation.
local function sentence_start(inlines, i)
  local j = i - 1
  while j >= 1 and (inlines[j].t == "Space" or inlines[j].t == "SoftBreak"
                    or inlines[j].t == "LineBreak") do
    j = j - 1
  end
  if j < 1 then
    return true
  end
  local prev = inlines[j]
  return prev.t == "Str" and prev.text:match("[%.%?%!]$") ~= nil
end

function Inlines(inlines)
  for i = 1, #inlines do
    local el = inlines[i]
    if el.t == "Cite" then
      local ids = {}
      local all_eq = true
      for _, c in ipairs(el.citations) do
        if c.id:match("^eq%-") then
          table.insert(ids, "\\eqref{" .. c.id .. "}")
        else
          all_eq = false
        end
      end
      if all_eq and #ids > 0 then
        local body
        if #ids == 1 then
          body = ids[1]
        elseif #ids == 2 then
          body = ids[1] .. " and " .. ids[2]
        else
          body = table.concat(ids, ", ", 1, #ids - 1) .. ", and " .. ids[#ids]
        end
        local head = ""
        if sentence_start(inlines, i) then
          head = (#ids == 1) and "Equation~" or "Equations~"
        end
        inlines[i] = pandoc.RawInline("latex", head .. body)
      end
    end
  end
  return inlines
end
